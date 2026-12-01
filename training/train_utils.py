import os

import torch
import transformers
from accelerate.logging import get_logger

logger = get_logger(__name__, log_level="INFO")


def set_requires_grad(parameters, requires_grad):
    for p in parameters:
        p.requires_grad = requires_grad


def configure_vision_tower(model, training_args, compute_dtype, device):
    vision_tower = model.qwen3_5_with_expert.vlm_backbone.model.visual
    vision_tower.to(dtype=compute_dtype, device=device)
    set_requires_grad(
        vision_tower.parameters(),
        not training_args.freeze_vision_tower,
    )
    


def configure_llm(model, training_args):
    lm_head = model.qwen3_5_with_expert.vlm_backbone.lm_head.parameters()
    set_requires_grad(lm_head, not training_args.freeze_lm_head)

    llm_params = model.qwen3_5_with_expert.vlm_backbone.model.parameters()
    set_requires_grad(llm_params, not training_args.freeze_llm)

    expert_params = model.qwen3_5_with_expert.expert.parameters()
    set_requires_grad(expert_params, not training_args.freeze_expert)
    if getattr(model, "motion_prior", None) is not None:
        set_requires_grad(model.motion_prior.parameters(), not training_args.freeze_expert)

    if getattr(training_args, "use_mam_memory", False):
        if getattr(model, "mam_memory_encoder", None) is not None:
            set_requires_grad(model.mam_memory_encoder.parameters(), not getattr(training_args, "freeze_mam", False))


    # expert_embed_tokens = model.qwen3_5_with_expert.expert.embed_tokens.parameters()
    # set_requires_grad(expert_embed_tokens, False)


def configure_training_stage(model, args):
    """Authoritative freeze policy for the frozen-prefix experiments."""
    objective = getattr(args, "training_objective", "legacy")
    model.config.freeze_mam = getattr(args, "freeze_mam", False)
    model.config.freeze_vision_tower = getattr(args, "freeze_vision_tower", objective != "full_joint")
    source_head = model.motion_prior
    if getattr(source_head, 'template_conditioned', False):
        if objective == 'full_joint':
            if 'shape_centers' not in source_head.spec['provenance']:
                raise ValueError('Full joint training needs the original motion class centers')
        elif objective != 'expert_adapt' or not getattr(args, 'freeze_mam', False):
            raise ValueError('Template prior requires expert_adapt with frozen MAM')
    if objective == "legacy":
        if source_head is not None:
            raise ValueError("Observation-conditioned source requires an explicit training_objective")
        return
    if objective in ("prior_warmup", "flow_joint") and source_head is None:
        raise ValueError(f"{objective} requires an observation-conditioned source head")
    if args.gradient_checkpointing or model.config.use_action_prefix_conditioning:
        raise ValueError("Frozen-prefix stages do not support checkpointing/APC")
    set_requires_grad(model.parameters(), False)
    if source_head is not None:
        source_head.float()
        if getattr(source_head, 'template_conditioned', False):
            source_head.reset_basis()
        set_requires_grad(source_head.parameters(), objective != "expert_adapt")
        if getattr(source_head, "template_conditioned", False):
            set_requires_grad(source_head.prediction_head.history_encoder.parameters(), False)
    if objective != "prior_warmup":
        expert = model.qwen3_5_with_expert.expert
        # FP32 trainable parameters/optimizer states, BF16 autocast for compute.
        expert.float()
        for name, param in expert.named_parameters():
            param.requires_grad = not name.startswith("embed_tokens.")
    if objective == "full_joint":
        # The prefix trains here, so it must also leave eval(); `model.train()`
        # below re-reads the objective and skips the frozen-prefix eval() calls.
        backbone = model.qwen3_5_with_expert.vlm_backbone
        for name, param in backbone.named_parameters():
            if name.startswith(("model.visual.", "visual.")):
                param.requires_grad = not args.freeze_vision_tower
            elif name.startswith("lm_head."):
                param.requires_grad = not args.freeze_lm_head
            else:
                param.requires_grad = not args.freeze_llm
        if not args.freeze_vision_tower and not any(
                n.startswith(("model.visual.", "visual.")) for n, _ in backbone.named_parameters()):
            raise ValueError("freeze_vision_tower=False but no vision tower was found on the backbone")
        # MAM sits in the prefix and is trained jointly on the mainline, so it
        # follows the prefix rather than staying frozen like the earlier stages.
        if model.mam_memory_encoder is not None:
            set_requires_grad(model.mam_memory_encoder.parameters(), not getattr(args, "freeze_mam", False))
    model.training_objective = objective
    model.prior_loss_weight = args.prior_loss_weight
    model.fm_stop_weight = getattr(args, "fm_stop_weight", 1.0)
    # Recorded on the config too: the weight changes what a checkpoint was
    # trained to optimize, so it has to be recoverable from the checkpoint
    # rather than only from the launcher that produced it.
    model.config.fm_stop_weight = model.fm_stop_weight
    model.config.training_objective = objective
    model.config.prefix_first_action_mask = True
    model.config.expert_adapted = objective != "prior_warmup"
    model.config.runtime_vlm_prefix_cache_size = 0
    model.clear_mam_event_cache()
    model.train(model.training)
    logger.info("Stage %s trainable parameters: %s", objective,
                {prefix: sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith(prefix))
                 for prefix in ("motion_prior", "qwen3_5_with_expert.expert",
                                "qwen3_5_with_expert.vlm_backbone", "mam_memory_encoder")})

def configure_processor(processor, dataset, training_args):
    if training_args.chat_template:
        import json

        chat_template = json.load(open(training_args.chat_template))["chat_template"]
        processor.chat_template = processor.tokenizer.chat_template = chat_template
        logger.info("Set chat template", main_process_only=True)

    if dataset.lerobot_dataset:
        logger.info(f"Set features, stats and mode {training_args.state_mode}", main_process_only=True)
        robo_config = dataset.lerobot_dataset.configuration
        robo_config["max_action_dim"] = training_args.max_action_dim
        robo_config["action_chunk_size"] = training_args.chunk_size
        # processor.set_normalization(robo_config)

        logger.info("Set Qwen3.5 VL min-max pixels", main_process_only=True)
        processor.image_processor.min_pixels = training_args.image_min_pixels
        processor.image_processor.max_pixels = training_args.image_max_pixels


def smart_tokenizer_and_embedding_resize(
    processor: transformers.ProcessorMixin,
    model: transformers.PreTrainedModel,
):
    from model.constants import (
        DEFAULT_IMAGE_TOKEN,
        DEFAULT_VIDEO_TOKEN,
        VISION_START_TOKEN,
    )

    tokenizer = processor.tokenizer
    # openfly_special_tokens = [
    #     ACTION_START_TOKEN,
    #     DEFAULT_ACTION_TOKEN,
    #     PASS_ACTION_TOKEN,
    #     ACTION_END_TOKEN,
    #     STATE_START_TOKEN,
    #     DEFAULT_STATE_TOKEN,
    #     STATE_END_TOKEN,
    #     TASK_VLA_TOKEN,
    # ]
    # num_new_tokens = tokenizer.add_tokens(openfly_special_tokens, special_tokens=True)

    # if num_new_tokens > 0:
    #     model.resize_token_embeddings(len(tokenizer))
    #     input_embeddings = model.get_input_embeddings().weight.data
    #     output_embeddings = model.get_output_embeddings().weight.data

    #     input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
    #     output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

    #     input_embeddings[-num_new_tokens:] = input_embeddings_avg
    #     output_embeddings[-num_new_tokens:] = output_embeddings_avg
    #     new_token_ids = tokenizer.convert_tokens_to_ids(eo1_special_tokens)
    #     logger.warning(
    #         f"New tokens {list(zip(eo1_special_tokens, new_token_ids, strict=False))}",
    #         main_process_only=True,
    #     )

    def set_token_ids(model, tokenizer, token_dict):
        for key, token in token_dict.items():
            token_id = tokenizer.convert_tokens_to_ids(token)
            setattr(model.model.config, key, token_id)
            setattr(model.config.text_config, key, token_id)

    token_dict = {
        # "state_token_id": DEFAULT_STATE_TOKEN,
        # "action_token_start_id": ACTION_START_TOKEN,
        # "action_token_id": DEFAULT_ACTION_TOKEN,
        # "action_pass_id": PASS_ACTION_TOKEN,
        "vision_token_start_id": VISION_START_TOKEN,
        "image_token_id": DEFAULT_IMAGE_TOKEN,
        "video_token_id": DEFAULT_VIDEO_TOKEN,
    }

    set_token_ids(model, tokenizer, token_dict)
    print('len(tokenizer)', len(tokenizer))
    # processor.action_token_id = model.model.config.action_token_id
    # processor.action_pass_id = model.model.config.action_pass_id
    # return num_new_tokens


def find_target_linear_names(model, num_lora_modules=-1, lora_namespan_exclude=None, verbose=True):
    if lora_namespan_exclude is None:
        lora_namespan_exclude = []
    linear_cls = torch.nn.modules.Linear
    embedding_cls = torch.nn.modules.Embedding
    lora_module_names = []

    for name, module in model.named_modules():
        if any(ex_keyword in name for ex_keyword in lora_namespan_exclude):
            continue
        if isinstance(module, (linear_cls, embedding_cls)):
            lora_module_names.append(name)

    if num_lora_modules > 0:
        lora_module_names = lora_module_names[-num_lora_modules:]
    if verbose:
        print(f"Found {len(lora_module_names)} lora modules: {lora_module_names}")
    return lora_module_names


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def aggregate_dataset_length(dataset):
    import bisect

    from torch.utils.data import DataLoader
    from tqdm import tqdm

    dataset.mm_dataset.sample_actions = False
    total_data_len = len(dataset)
    mm_dataset_len = len(dataset.mm_dataset)
    lerobot_dataset_len = len(dataset.lerobot_dataset) if hasattr(dataset, 'lerobot_dataset') and dataset.lerobot_dataset else 0

    num_workers = int(os.environ.get("DATASET_NUM_PROCESSES", 8))
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True)
    data_iter = iter(dataloader)
    logger.info(f"Using {num_workers} workers to aggregate lengths ...")

    # 处理 LeRobot 数据集长度（如果存在）
    # lerobot_lengths = []
    # cumulative_sizes = []
    if lerobot_dataset_len > 0:
        cumulative_sizes = dataset.lerobot_dataset.cumulative_sizes
        lerobot_lengths = [len(dataset[mm_dataset_len + idx]["input_ids"]) for idx in [0] + cumulative_sizes[:-1]]
        for i, (repo_id, length) in enumerate(
            zip(dataset.lerobot_dataset.repo_ids, lerobot_lengths, strict=False)
        ):
            print(f"repo_id {repo_id}, avg len {length}, dataset len {len(dataset.lerobot_dataset._datasets[i])}")
    else:
        logger.info("No LeRobot dataset found, skipping LeRobot length calculation")

    lengths = []
    for i in tqdm(range(total_data_len), desc="Aggregating lengths"):
        if i < mm_dataset_len:
            # 多模态数据集样本
            mm_data = dataset.mm_dataset[i]
            len_i = mm_data.get("seq_length")
            if len_i is None:
                item = next(data_iter)
                len_i = item["input_ids"].shape[-1]
        else:
            # LeRobot 数据集样本（如果存在）
            if lerobot_dataset_len > 0 and cumulative_sizes:
                dataset_idx = bisect.bisect_right(cumulative_sizes, i - mm_dataset_len)
                len_i = lerobot_lengths[dataset_idx]
            else:
                # 如果没有 LeRobot 数据集，通过数据加载器获取长度
                item = next(data_iter)
                len_i = item["input_ids"].shape[-1]
        lengths.append(len_i)

    dataset.mm_dataset.sample_actions = True
    dataset.cached_lengths = lengths
    dataset.__setattr__("cached_lengths", lengths)
    assert len(lengths) == total_data_len, f"Length mismatch: {len(lengths)} != {total_data_len}"
    return lengths
