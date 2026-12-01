import os
import sys
from pathlib import Path

from training.config import load_config

import torch
_mp_sharing_strategy = os.environ.get("TORCH_MP_SHARING_STRATEGY", "file_descriptor")
torch.multiprocessing.set_sharing_strategy(_mp_sharing_strategy)
from accelerate.logging import get_logger
from accelerate.utils import broadcast_object_list
from transformers import HfArgumentParser
from transformers.trainer_utils import get_last_checkpoint

from data.dataset import make_supervised_data_module
from model.aerobrain import AeroBrain
from model.configuration import AeroBrainConfig
from training.config import configure_msp
from model.constants import DEFAULT_HISTORY_TOKEN

from training.pipeline_config import TrainPipelineConfig
from training.train_utils import (
    aggregate_dataset_length,
    configure_llm,
    configure_processor,
    configure_vision_tower,
    find_target_linear_names,
)
from training.trainer import AeroBrainTrainer
from transformers import AutoProcessor
logger = get_logger(__name__, log_level="INFO")

def _configure_mam_memory(model: AeroBrain, training_args: TrainPipelineConfig) -> None:
    model.config.use_mam_memory = training_args.use_mam_memory
    model.config.mam_history_steps = training_args.mam_history_steps
    model.config.mam_tau_percentile = training_args.mam_tau_percentile
    model.config.mam_lambda_visual = training_args.mam_lambda_visual
    model.config.mam_nms_gap = training_args.mam_nms_gap
    model.config.mam_m_max = training_args.mam_m_max
    model.config.mam_tokens_per_event = training_args.mam_tokens_per_event
    model.config.mam_prompt_text = training_args.mam_prompt_text or ""
    model.config.mam_chunk_boundary_mode = training_args.mam_chunk_boundary_mode
    model.config.mam_event_mode = training_args.mam_event_mode
    model.config.mam_tau_action = training_args.mam_tau_action
    model.config.mam_max_seg_steps = training_args.mam_max_seg_steps
    model.config.mam_min_gap = training_args.mam_min_gap
    model.config.mam_live_tail = training_args.mam_live_tail

    if training_args.use_mam_memory and getattr(model, "mam_memory_encoder", None) is None:
        ref_param = next(model.parameters())
        model.mam_memory_encoder = model._make_mam_memory_encoder().to(
            device=ref_param.device, dtype=ref_param.dtype
        )


def _configure_linear_state_handoff(
    model: AeroBrain,
    training_args: TrainPipelineConfig,
) -> None:
    """Apply the training switch even when resuming an older checkpoint."""
    enabled = bool(training_args.share_linear_attention_state)
    model.config.share_linear_attention_state = enabled
    model.config.qwen3_5_with_expert_config.share_linear_attention_state = enabled
    model.qwen3_5_with_expert.config.share_linear_attention_state = enabled
    model.qwen3_5_with_expert.expert.share_linear_attention_state = enabled


def _configure_action_prefix_conditioning(
    model: AeroBrain,
    training_args: TrainPipelineConfig,
) -> None:
    """Enable RTC train-time action-prefix conditioning, creating the
    committed-prefix marker even when resuming a checkpoint that predates it."""
    enabled = bool(training_args.use_action_prefix_conditioning)
    model.config.use_action_prefix_conditioning = enabled
    model.config.action_prefix_max_len = int(training_args.action_prefix_max_len)
    model.config.action_prefix_p_zero = float(training_args.action_prefix_p_zero)
    model.config.action_prefix_noise_std = float(training_args.action_prefix_noise_std)
    if enabled:
        model._ensure_committed_action_embed()


def train():
    parser = HfArgumentParser(TrainPipelineConfig)
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        (training_args,) = parser.parse_dict(load_config(sys.argv[1]))
    else:
        (training_args,) = parser.parse_args_into_dataclasses()
    from transformers import set_seed
    set_seed(training_args.seed)
    training_args.output_dir = broadcast_object_list([training_args.output_dir])[0]
    logger.info(f"set output-dir to {training_args.output_dir}")
    # configure model
    compute_dtype = (
        torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32)
    )
    if training_args.training_objective != "legacy" and training_args.deepspeed:
        raise ValueError("Frozen-prefix stages currently support native Trainer/DDP, not DeepSpeed")
    resume_checkpoint = (
        get_last_checkpoint(training_args.output_dir)
        if training_args.auto_resume and Path(training_args.output_dir).is_dir() else None
    )
    model_source = resume_checkpoint or training_args.model_name_or_path
    if model_source is None:
        settings = configure_msp(training_args.to_dict(), training_args)
        # Optional CLI values must not replace model defaults with None.
        settings = {k: v for k, v in settings.items() if v is not None}
        model = AeroBrain.from_vlm_pretrained(
            training_args.vlm_name_or_path,
            expert_config=None,
            torch_dtype=compute_dtype,
            **settings
        )
        # model.build_projector(dtype=torch.float32)
    else:
        config = AeroBrainConfig.from_pretrained(model_source)
        if resume_checkpoint and training_args.training_objective != getattr(config, "training_objective", "legacy"):
            raise ValueError("Cannot change training_objective during auto_resume; use a new output directory")
        had_motion_prior = config.motion_prior_config is not None
        settings = configure_msp(config.to_dict(), training_args, resuming=bool(resume_checkpoint))
        config = AeroBrainConfig(**settings)
        model, loading_info = AeroBrain.from_pretrained(
            model_source,
            config=config,
            ignore_mismatched_sizes=training_args.training_objective == "legacy",
            output_loading_info=True,
            dtype=compute_dtype
        )
        if training_args.training_objective != "legacy":
            allowed_new_prefixes = []
            if not had_motion_prior and config.motion_prior_config is not None:
                allowed_new_prefixes.append("motion_prior.")
            unexpected_missing = [
                k for k in loading_info.get("missing_keys", [])
                if not any(k.startswith(prefix) for prefix in allowed_new_prefixes)
            ]
            if unexpected_missing or loading_info.get("mismatched_keys"):
                raise ValueError(f"Unexpected checkpoint mismatch: {loading_info}")
    if getattr(model.motion_prior, 'template_conditioned', False):
        from model.msp.template_prior_loading import load_prediction_head
        load_prediction_head(model, training_args.motion_prediction_head_path,
                             model_source, resuming=bool(resume_checkpoint),
                             has_embedded_head=bool(model_source and had_motion_prior),
                             training_objective=training_args.training_objective)
    model.token_merge = training_args.token_merge
    model.config.token_merge = training_args.token_merge
    model.config.history_size = training_args.history_size
    model.config.use_history = bool(training_args.history_size and training_args.history_size > 0)
    model.config.history_sampling = training_args.history_sampling
    _configure_mam_memory(model, training_args)
    _configure_linear_state_handoff(model, training_args)
    _configure_action_prefix_conditioning(model, training_args)

    # load processor and resize embeddings
    processor = AutoProcessor.from_pretrained(
        training_args.processor_name_or_path,
        padding_side="right",
    )

    special_tokens_to_add = [DEFAULT_HISTORY_TOKEN]
    special_tokens_dict = {
        'additional_special_tokens': special_tokens_to_add,
    }
    if not all(t in processor.tokenizer.all_special_tokens for t in special_tokens_dict['additional_special_tokens']):
        num_added_toks = processor.tokenizer.add_special_tokens(special_tokens_dict)
        print(f"Added {num_added_toks} tokens")
    vlm_backbone = model.qwen3_5_with_expert.vlm_backbone
    if vlm_backbone.get_input_embeddings().num_embeddings != len(processor.tokenizer):
        vlm_backbone.resize_token_embeddings(len(processor.tokenizer))
        print(f"Resized token embeddings to {len(processor.tokenizer)} tokens")
    model.config.vocab_size = len(processor.tokenizer)
    model.config.vlm_config.text_config.vocab_size = len(processor.tokenizer)

    # 无论是否新增 token，都从 tokenizer 获取真实 id 写入 config
    history_token_id = processor.tokenizer.convert_tokens_to_ids(DEFAULT_HISTORY_TOKEN)
    model.config.history_token_id = history_token_id
    print(f"history_token_id: {history_token_id}")
    print(processor.tokenizer.all_special_tokens)

    # Tokenize the MAM prompt text once so the model can prepend it as
    # natural-language framing before every MAM memory block.
    if getattr(training_args, "use_mam_memory", False):
        prompt_text = (getattr(training_args, "mam_prompt_text", "") or "").strip()
        if prompt_text:
            prompt_ids = processor.tokenizer.encode(prompt_text, add_special_tokens=False)
            model.config.mam_prompt_token_ids = list(prompt_ids)
            print(f"mam_prompt_text='{prompt_text}' → {len(prompt_ids)} ids: {prompt_ids}")
        else:
            model.config.mam_prompt_token_ids = []
            print("mam_prompt_text empty; skipping textual framing")
    # configure model
    configure_llm(model, training_args)
    configure_vision_tower(model, training_args, compute_dtype, training_args.device)
    model.config.chunk_size = training_args.chunk_size

    # lora peft tuning
    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model
        lora_namespan_exclude = training_args.lora_namespan_exclude
        peft_config = LoraConfig(
            r=training_args.lora_rank,
            lora_alpha=training_args.lora_alpha,
            target_modules=find_target_linear_names(
                model,
                lora_namespan_exclude=lora_namespan_exclude,
                num_lora_modules=training_args.num_lora_modules,
            ),
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias,
        )
        if training_args.bits == 16:
            if training_args.bf16:
                model.to(torch.bfloat16)
            if training_args.fp16:
                model.to(torch.float16)
        logger.info("adding LoRA to the model...", main_process_only=True)
        model = get_peft_model(model, peft_config)

    from training.train_utils import configure_training_stage
    configure_training_stage(model, training_args)

    # load dataset
    # Targets inherit checkpoint coordinates; state and memory keep dataset statistics.
    from types import SimpleNamespace
    training_args.action_target_config = SimpleNamespace(
        action_normalization=getattr(model.config, "action_normalization", "legacy_env"),
        conditioning_normalization=getattr(model.config, "conditioning_normalization", "legacy_dataset"),
        motion_environments=((model.config.motion_prior_config or {}).get('environments')
                             if getattr(model.motion_prior, 'template_conditioned', False) else None),
    )
    data_module = make_supervised_data_module(processor=processor, args=training_args)
    configure_processor(processor, data_module["train_dataset"], training_args)
    data_module["train_dataset"][0]
    # 如果 yaml 里没有 eval_lerobot_datasets，自动关闭 eval
    if data_module["eval_dataset"] is None:
        training_args.eval_strategy = "no"
    model.config.use_cache = False
    if training_args.gradient_checkpointing:
        model.qwen3_5_with_expert.vlm_backbone.enable_input_require_grads()
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}

    # trainable params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.warning(
        f"{total_params=}, {trainable_params=}, [{trainable_params / total_params * 100}%]",
        main_process_only=True,
    )

    trainer = AeroBrainTrainer(model=model, processing_class=processor, args=training_args,**data_module)
    expected_world = os.environ.get("EXPECTED_WORLD_SIZE")
    if expected_world and trainer.accelerator.num_processes != int(expected_world):
        raise ValueError(f"Distributed size mismatch: expected {expected_world}, got {trainer.accelerator.num_processes}")
    if expected_world:
        logger.warning(
            f"DDP_READY world_size={trainer.accelerator.num_processes} "
            f"global_batch={training_args.per_device_train_batch_size * trainer.accelerator.num_processes * training_args.gradient_accumulation_steps} "
            f"train_rows={len(data_module['train_dataset'])} "
            f"epochs={training_args.num_train_epochs}", main_process_only=True)

    # aggregate data lengths for packing
    if training_args.pack_dataset:
        import numpy as np

        dataset = data_module["train_dataset"].dataset
        lengths = None
        if trainer.accelerator.is_main_process:
            lengths = aggregate_dataset_length(dataset)
        lengths = broadcast_object_list([lengths])[0]
        dataset.cached_lengths = lengths

        data_module["train_dataset"]._pack()
        packed_lens = data_module["train_dataset"].packed_lengths
        logger.info(
            f"group length {len(lengths)=}, {min(lengths)=}, {max(lengths)=},",
            f"packed data {len(packed_lens)=}, {min(packed_lens)=}, {max(packed_lens)=}, {np.mean(packed_lens)=}",
            main_process_only=True,
        )
    if resume_checkpoint:
        logger.info("resume from checkpoint")
        trainer.train(resume_from_checkpoint=resume_checkpoint)
    else:
        trainer.train()


    model.config.use_cache = True
    trainer.save_state()
    trainer.save_model(f"{training_args.output_dir}/checkpoint-final-{trainer.state.global_step}")



if __name__ == "__main__":
    train()
