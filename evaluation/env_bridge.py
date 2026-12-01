import os
import time
import json
import threading
import queue
import subprocess
import shlex
import signal
import socket
import numpy as np
import cv2
import open3d as o3d
import airsim
from unrealcv import Client
from .common import euler_to_quaternion
import io
import math
try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None

from .voxel_map import VoxelMap, Occupied
from typing import Optional


AIRSIM_API_PORT = 41451
UE_UNREALCV_PORT = 9000


def _stop_simulator(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=8)
            return
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


class AirsimBridge:
    def __init__(self, env_name):
        self.env_name = env_name
        self.port = AIRSIM_API_PORT
        self._startup_error = None
        self.process = None
        self._sim_thread = threading.Thread(target=self._init_airsim_sim)
        self._sim_thread.start()

        self._wait_for_airsim_ready(timeout_sec=120)

        self._client = airsim.MultirotorClient(port=self.port)
        self._ensure_airsim_connection(timeout_sec=30)
        self._client.enableApiControl(True)
        self._client.armDisarm(True)

        self.distance_to_goal = []
        self.spl = []
        self.success = []
        self.traj_len = 0
        self.pass_len = 1e-3
        self.osr = []

    @staticmethod
    def _can_connect(port, host="127.0.0.1", timeout=1.0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            try:
                sock.connect((host, port))
                return True
            except OSError:
                return False

    def _wait_for_airsim_ready(self, timeout_sec=120):
        start_time = time.time()
        while time.time() - start_time < timeout_sec:
            if self._startup_error is not None:
                raise RuntimeError(f"Failed to start AirSim scene '{self.env_name}': {self._startup_error}")

            if self.process is not None:
                poll_code = self.process.poll()
                if poll_code is not None:
                    raise RuntimeError(
                        f"AirSim process exited early for scene '{self.env_name}' with code {poll_code}"
                    )

            if self._can_connect(self.port):
                return

            time.sleep(1)

        raise TimeoutError(
            f"Timed out waiting for AirSim API on port {self.port} (scene: {self.env_name})"
        )

    def _ensure_airsim_connection(self, timeout_sec=30):
        start_time = time.time()
        last_error = None
        while time.time() - start_time < timeout_sec:
            try:
                if self._client.ping():
                    print(f"Connected to AirSim on port {self.port}")
                    return
            except Exception as exc:
                last_error = exc
            time.sleep(1)

        raise RuntimeError(
            f"AirSim RPC ping failed on port {self.port} after {timeout_sec}s. Last error: {last_error}"
        )

    def _init_airsim_sim(self):
        try:
            if self._can_connect(self.port, host="127.0.0.1"):
                print(f"Using externally started AirSim on port {self.port}")
                return

            env_dir = "envs/airsim/" + self.env_name

            settings_path = None
            for root, dirs, files in os.walk(env_dir):
                if 'settings.json' in files:
                    settings_path = os.path.join(root, 'settings.json')
                    break
            if settings_path is None:
                raise ValueError(f"settings.json not found in {env_dir}")

            with open(settings_path, 'r', encoding='utf-8') as f:
                settings = json.load(f)
            if settings.get('ApiServerPort') != self.port:
                settings['ApiServerPort'] = self.port
                with open(settings_path, 'w', encoding='utf-8') as f:
                    json.dump(settings, f, indent=4)
                print(f"Updated settings.json port to fixed port {self.port}: {settings_path}")
            else:
                print(f"Using fixed AirSim port {self.port}: {settings_path}")

            if not os.path.exists(env_dir):
                raise ValueError(f"Specified directory {env_dir} does not exist")

            start_script = f"{env_dir}/LinuxNoEditor/start.sh"
            if not os.path.exists(start_script):
                raise ValueError(f"start script not found: {start_script}")

            command = ["bash", start_script, *shlex.split(os.environ.get("AIRBRAIN_SIM_ARGS", ""))]
            self.process = subprocess.Popen(
                command,
                start_new_session=True,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as exc:
            self._startup_error = exc

    def set_camera_pose(self, x, y, z, pitch, yaw, roll):
        target_pose = airsim.Pose(airsim.Vector3r(x, -y, -z),
                                  airsim.to_quaternion(math.radians(pitch), 0, math.radians(-yaw)))
        self._client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
        self._client.simSetVehiclePose(target_pose, True)

    def get_collision_info(self):
        try:
            return self._client.simGetCollisionInfo()
        except Exception as exc:
            print(f"Failed to query AirSim collision info: {exc}")
            return None

    def is_collision(self):
        collision_info = self.get_collision_info()
        if collision_info is None:
            return False
        return bool(collision_info.has_collided)

    def set_drone_pos(self, x, y, z, pitch, yaw, roll):
        self._client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
        qua = euler_to_quaternion(pitch, -yaw, roll)
        target_pose = airsim.Pose(airsim.Vector3r(x, y, z),
                                  airsim.Quaternionr(qua[0], qua[1], qua[2], qua[3]))
        self._client.simSetVehiclePose(target_pose, True)
        self._client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
        time.sleep(0.1)

    def _camera_init(self):
        '''Camera initialization'''
        camera_pose = airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(math.radians(15), 0, 0))
        self._client.simSetCameraPose("0", camera_pose)
        time.sleep(1)

    def _drone_init(self):
        '''Drone initialization'''
        self.set_drone_pos(0, 0, 0, 0, 0, 0)
        time.sleep(1)

    def get_camera_data(self, camera_type = 'color'):
        valid_types = {'color', 'object_mask', 'depth'}
        if camera_type not in valid_types:
            raise ValueError(f"Invalid camera type. Expected one of {valid_types}, but got '{camera_type}'.")

        if camera_type == 'color':
            image_type = airsim.ImageType.Scene
        elif camera_type == 'depth':
            image_type = airsim.ImageType.DepthPlanar
        else:
            image_type = airsim.ImageType.Segmentation

        responses = self._client.simGetImages([airsim.ImageRequest('front_custom', image_type, False, False)])
        response = responses[0]
        if response.pixels_as_float:
            img_data = np.array(response.image_data_float, dtype=np.float32)
            img_data = np.reshape(img_data, (response.height, response.width))
        else:
            img_data = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            img_data = img_data.reshape(response.height, response.width, 3)

        return img_data

    def save_image(self, image_data, file_path):
        cv2.imwrite(file_path, image_data)

    def process_camera_data(self, file_path, camera_type='color'):
        img = self.get_camera_data(camera_type)
        self.save_image(img, file_path)
        print("Image saved")


    def stop(self):
        _stop_simulator(self.process)
        self.process = None


def import_gs_airsim():
    try:
        import airsim_ue5 as gs_airsim
    except ImportError:
        import airsim as gs_airsim
    return gs_airsim


class GSAirsimBridge:
    def __init__(self, env_name):
        self.env_name = env_name
        self.ip = "127.0.0.1"
        self.port = AIRSIM_API_PORT
        self.camera_name = "front_custom"
        self.camera_width = 2048
        self.camera_height = 1525
        self.camera_fov = 68.63654423298829
        self.hflip_capture = True
        self.pause_before_capture = False
        self.z_sign = -1.0
        self.yaw_offset_deg = 0.0
        self.vehicle_name = None
        self.airsim = import_gs_airsim()
        self._startup_error = None
        self.process = None
        self._sim_thread = threading.Thread(target=self._init_gs_sim)
        self._sim_thread.start()

        self._wait_for_gs_ready(timeout_sec=120)

        self._client = self.airsim.VehicleClient(ip=self.ip, port=self.port)
        self._client.confirmConnection()
        self._enable_api_control()

        self.distance_to_goal = []
        self.spl = []
        self.success = []
        self.traj_len = 0
        self.pass_len = 1e-3
        self.osr = []

    def _wait_for_gs_ready(self, timeout_sec=120):
        start_time = time.time()
        while time.time() - start_time < timeout_sec:
            if self._startup_error is not None:
                raise RuntimeError(f"Failed to start GS AirSim scene '{self.env_name}': {self._startup_error}")

            if self.process is not None:
                poll_code = self.process.poll()
                if poll_code is not None:
                    raise RuntimeError(
                        f"GS AirSim process exited early for scene '{self.env_name}' with code {poll_code}"
                    )

            if AirsimBridge._can_connect(self.port, host=self.ip):
                return

            time.sleep(1)

        raise TimeoutError(
            f"Timed out waiting for GS AirSim API on {self.ip}:{self.port} (scene: {self.env_name})"
        )

    def _init_gs_sim(self):
        try:
            if AirsimBridge._can_connect(self.port, host=self.ip):
                print(f"Using externally started GS AirSim on port {self.port}")
                return

            env_dir = os.path.join("envs", "gs_airsim", self.env_name)
            if not os.path.exists(env_dir):
                raise ValueError(f"Specified directory {env_dir} does not exist")

            settings_path = None
            for root, dirs, files in os.walk(env_dir):
                if "settings.json" in files:
                    settings_path = os.path.join(root, "settings.json")
                    break
            if settings_path is None:
                raise ValueError(f"settings.json not found in {env_dir}")

            with open(settings_path, "r", encoding="utf-8") as f:
                settings = json.load(f)
            vehicles = settings.get("Vehicles", {})
            for vehicle in vehicles.values():
                camera_cfg = vehicle.get("Cameras", {}).get(self.camera_name)
                if not camera_cfg:
                    continue
                for capture_setting in camera_cfg.get("CaptureSettings", []):
                    if capture_setting.get("ImageType") == 0:
                        self.camera_width = int(capture_setting.get("Width", self.camera_width))
                        self.camera_height = int(capture_setting.get("Height", self.camera_height))
                        self.camera_fov = float(capture_setting.get("FOV_Degrees", self.camera_fov))
                        break
                break
            if settings.get("ApiServerPort") != self.port:
                settings["ApiServerPort"] = self.port
                with open(settings_path, "w", encoding="utf-8") as f:
                    json.dump(settings, f, indent=4)
                print(f"Updated GS settings.json port to fixed port {self.port}: {settings_path}")
            else:
                print(f"Using fixed GS AirSim port {self.port}: {settings_path}")

            start_script = os.path.abspath(os.path.join(env_dir, "gs.sh"))
            if not os.path.exists(start_script):
                raise ValueError(f"GS start script not found: {start_script}")

            self.process = subprocess.Popen(
                ["bash", start_script, *shlex.split(os.environ.get("AIRBRAIN_SIM_ARGS", ""))],
                cwd=env_dir,
                start_new_session=True,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as exc:
            self._startup_error = exc

    def _enable_api_control(self):
        try:
            self._client.enableApiControl(True)
        except Exception as exc:
            print(f"Warning: GS enableApiControl(True) failed: {exc}")

    def set_camera_pose(self, x, y, z, pitch, yaw, roll):
        target_pose = self.airsim.Pose(
            self.airsim.Vector3r(float(x), float(y), self.z_sign * float(z)),
            self.airsim.to_quaternion(
                math.radians(float(pitch)),
                math.radians(float(roll)),
                math.radians(float(yaw) + self.yaw_offset_deg),
            ),
        )
        if hasattr(self._client, "simPause"):
            self._client.simPause(False)
        self._client.simSetVehiclePose(target_pose, True)
        time.sleep(0.05)

    def get_camera_data(self, camera_type="color"):
        valid_types = {"color", "object_mask", "depth"}
        if camera_type not in valid_types:
            raise ValueError(f"Invalid camera type. Expected one of {valid_types}, but got '{camera_type}'.")

        if camera_type == "color":
            image_type = self.airsim.ImageType.Scene
        elif camera_type == "depth":
            image_type = self.airsim.ImageType.DepthPlanar
        else:
            image_type = self.airsim.ImageType.Segmentation

        if self.pause_before_capture and hasattr(self._client, "simPause"):
            self._client.simPause(True)
            time.sleep(0.05)

        responses = self._client.simGetImages([
            self.airsim.ImageRequest(self.camera_name, image_type, camera_type == "depth", False)
        ])
        response = responses[0]
        if response.pixels_as_float:
            img_data = np.array(response.image_data_float, dtype=np.float32)
            img_data = np.reshape(img_data, (response.height, response.width))
        else:
            img_data = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            img_data = img_data.reshape(response.height, response.width, 3)

        if self.hflip_capture:
            img_data = cv2.flip(img_data, 1)

        if self.pause_before_capture and hasattr(self._client, "simPause"):
            self._client.simPause(False)
        return img_data

    def save_image(self, image_data, file_path):
        cv2.imwrite(file_path, image_data)

    def process_camera_data(self, file_path, camera_type="color"):
        img = self.get_camera_data(camera_type)
        self.save_image(img, file_path)
        print("Image saved")

    def stop(self):
        _stop_simulator(self.process)
        self.process = None


class UEBridge:
    def __init__(self, ue_ip, ue_port, env_name):
        self.env_name = env_name
        time.sleep(10)

        ue_port = int(ue_port or UE_UNREALCV_PORT)
        self._ue_ip = ue_ip
        self._ue_port = ue_port
        self.modify_port_in_ini(ue_port, env_name)
        print(f"Using fixed UnrealCV port: {ue_port}")

        self.env_name = env_name
        self._sim_thread = threading.Thread(target=self._init_ue_sim, daemon=True)
        self._sim_thread.start()
        time.sleep(15)

        self._client = Client((ue_ip, ue_port))
        self._connection_check()

        self._camera_init()
        print("cam init")

        self.distance_to_goal = []
        self.spl = []
        self.success = []
        self.traj_len = 0
        self.pass_len = 1e-3
        self.osr = []

    def find_available_port(self):
        port = 9000
        while True:
            result = subprocess.run(['lsof', f'-i:{port}'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            netstat_output = result.stdout.decode()

            if f'PID' not in netstat_output:
                return port
            port += 1

    def modify_port_in_ini(self, port, ue_env_name):
        ini_file = f"envs/ue/{ue_env_name}/City_UE52/Binaries/Linux/unrealcv.ini"
        with open(ini_file, 'r', encoding='utf-8') as file:
            lines = file.readlines()

        updated_lines = []
        found_port = False
        changed = False
        for line in lines:
            if line.startswith("Port="):
                found_port = True
                fixed_line = f"Port={port}\n"
                updated_lines.append(fixed_line)
                changed = changed or line != fixed_line
            else:
                updated_lines.append(line)

        if not found_port:
            updated_lines.append(f"Port={port}\n")
            changed = True

        if changed:
            with open(ini_file, 'w', encoding='utf-8') as file:
                file.writelines(updated_lines)
            print(f"Updated unrealcv.ini port to fixed port {port}: {ini_file}")

    def _init_ue_sim(self):
        if AirsimBridge._can_connect(self._ue_port, host=self._ue_ip):
            print(f"Using externally started UnrealCV on port {self._ue_port}")
            return

        env_dir = "envs/ue/" + self.env_name
        if not os.path.exists(env_dir):
            raise ValueError(f"Specified directory {env_dir} does not exist")

        sim_args = shlex.split(os.environ.get("AIRBRAIN_SIM_ARGS", ""))
        if self.env_name == "env_ue_bigcity" and os.environ.get(
            "AIRBRAIN_UE_BIGCITY_DISABLE_CROWD", "true"
        ).strip().lower() not in {"0", "false", "no", "off"}:
            # ExecCmds is processed after the first world has started ticking.  In
            # CitySample that is occasionally too late: crowd actors can already
            # reach UCitySampleAnimInstance_Crowd::LinkAccessoryLayer and trip the
            # shared-linked-layer assertion.  Apply the same values as Engine.ini
            # command-line overrides so they are visible during config/startup,
            # then keep ExecCmds as a runtime fallback.
            startup_override = (
                "-ini:Engine:[ConsoleVariables]:"
                "ai.mass.scalability.SpawnDensityMultiplier=0,"
                "Mass.CrowdTurnOffVisualization=1,"
                "Mass.TrafficTurnOffVisualization=1,"
                "MassTraffic.NumTrafficVehiclesScale=0"
            )
            if not any(
                arg.lower().startswith("-ini:engine:[consolevariables]:")
                for arg in sim_args
            ):
                sim_args.append(startup_override)

            safety_commands = (
                "ai.mass.scalability.SpawnDensityMultiplier 0,"
                "Mass.CrowdTurnOffVisualization 1,"
                "Mass.TrafficTurnOffVisualization 1,"
                "MassTraffic.NumTrafficVehiclesScale 0"
            )
            for index, arg in enumerate(sim_args):
                if arg.lower().startswith("-execcmds="):
                    sim_args[index] = f"{arg},{safety_commands}"
                    break
            else:
                sim_args.append(f"-ExecCmds={safety_commands}")

        if self.env_name == "env_ue_smallcity":
            # UE 5.2's off-screen Vulkan present path consistently aborts for
            # Small City in FVulkanCommandBufferManager::WaitForCmdBuffer. The
            # DLC worker supplies an Xvfb display, so bypass the package script
            # (which hard-codes -RenderOffScreen) and use a regular X11
            # swapchain. Big City remains on its proven off-screen path.
            # Serialize RHI submission for the frame-zero Vulkan timing query.
            # The packaged engine can time out waiting for its command buffer.
            if "-norhithread" not in sim_args:
                sim_args.append("-norhithread")
            command = [
                os.path.abspath(
                    os.path.join(
                        env_dir, "City_UE52", "Binaries", "Linux", "CitySample"
                    )
                ),
                "City_UE52",
                *sim_args,
            ]
        else:
            command = [
                "bash",
                f"{env_dir}/CitySample.sh",
                *sim_args,
            ]

        self.process = subprocess.Popen(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        stdout, stderr = self.process.communicate()
        if self.process.returncode:
            # Keep failures visible to the DLC job log. Successful simulator
            # chatter can be large, but swallowing a crash hides its cause.
            for stream_name, output in (("stdout", stdout), ("stderr", stderr)):
                if output and output.strip():
                    tail = "\n".join(output.splitlines()[-60:])[-12000:]
                    print(
                        f"[UEBridge] {self.env_name} exited {self.process.returncode}; "
                        f"{stream_name} tail:\n{tail}",
                        flush=True,
                    )
        time.sleep(2)

    def stop(self):
        # Stop our simulator before disconnect: the SDK's disconnect() joins its
        # receive thread without a timeout, which can otherwise block cleanup.
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                process.wait(timeout=8)
            except Exception:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except Exception:
                    pass

        self._stop_crash_reporter()

        client = getattr(self, "_client", None)
        self._client = None
        if client is not None:
            def disconnect():
                try:
                    client.disconnect()
                except Exception:
                    pass
            cleanup = threading.Thread(target=disconnect, daemon=True)
            cleanup.start()
            cleanup.join(timeout=2)

        sim_thread = getattr(self, "_sim_thread", None)
        if sim_thread is not None and sim_thread.is_alive():
            sim_thread.join(timeout=10)

    def _stop_crash_reporter(self):
        """The reporter escapes the simulator process group and inherits sockets."""
        from pathlib import Path
        process = getattr(self, 'process', None)
        env_name = getattr(self, 'env_name', None)
        if process is None or env_name is None:
            return
        executable = (Path('envs/ue') / env_name / 'Engine/Binaries/Linux/CrashReportClient').resolve()
        crash_marker = f'-pid-{process.pid}-'
        for candidate in Path('/proc').iterdir():
            if not candidate.name.isdigit():
                continue
            try:
                if candidate.stat().st_uid != os.getuid() or (candidate / 'exe').resolve() != executable:
                    continue
                arguments = (candidate / 'cmdline').read_bytes().decode(errors='replace')
                if crash_marker in arguments:
                    os.kill(int(candidate.name), signal.SIGKILL)
            except (OSError, RuntimeError):
                continue

    def __del__(self):
        self.stop()

    def _connection_check(self):
        '''Check if connected'''
        try:
            connected = self._connect_client(self._client)
        except Exception:
            self.stop()
            raise
        if connected:
            print('UnrealCV connected successfully')
        else:
            self.stop()
            raise ConnectionError('UnrealCV is not connected')

    @staticmethod
    def _connect_client(client):
        # SDK receive threads inherit this daemon flag. A failed image request
        # must not keep Python alive until the 30-minute worker watchdog fires.
        outcome = queue.Queue(maxsize=1)
        def connect():
            try:
                outcome.put((True, client.connect()))
            except Exception as exc:
                outcome.put((False, exc))
        threading.Thread(target=connect, daemon=True).start()
        try:
            ok, value = outcome.get(timeout=30)
        except queue.Empty as exc:
            raise TimeoutError('UnrealCV connection timed out') from exc
        if not ok:
            raise ConnectionError('UnrealCV connection failed') from value
        return value

    def reconnect(self, attempts=5, retry_delay=2):
        """Refresh an UnrealCV client after a long, request-free setup phase."""
        client = getattr(self, "_client", None)
        if client is not None:
            try:
                client.disconnect()
            except Exception:
                pass

        last_error = None
        for attempt in range(1, attempts + 1):
            try:
                client = Client((self._ue_ip, self._ue_port))
                if self._connect_client(client):
                    self._client = client
                    print(f"UnrealCV reconnected successfully ({attempt}/{attempts})")
                    return
                last_error = RuntimeError("UnrealCV client.connect() returned false")
            except Exception as exc:
                last_error = exc
            time.sleep(retry_delay)

        raise ConnectionError(
            f"Failed to reconnect UnrealCV at {self._ue_ip}:{self._ue_port} "
            f"after {attempts} attempts"
        ) from last_error

    def _request(self, command, timeout_seconds=None):
        """Run an UnrealCV request with a real timeout and simulator liveness check."""
        if timeout_seconds is None:
            timeout_seconds = float(
                os.environ.get("AIRBRAIN_UNREALCV_REQUEST_TIMEOUT_SECONDS", "30")
            )

        outcome = queue.Queue(maxsize=1)
        client = self._client

        def request_worker():
            try:
                outcome.put((True, client.request(command)))
            except BaseException as exc:
                outcome.put((False, exc))

        worker = threading.Thread(
            target=request_worker,
            name="unrealcv-request",
            daemon=True,
        )
        worker.start()
        try:
            succeeded, value = outcome.get(timeout=timeout_seconds)
        except queue.Empty as exc:
            process = getattr(self, "process", None)
            return_code = process.poll() if process is not None else None
            detail = (
                f"; simulator exited with code {return_code}"
                if return_code is not None
                else ""
            )
            self.stop()
            raise TimeoutError(
                f"UnrealCV request timed out after {timeout_seconds:g}s: {command}{detail}"
            ) from exc

        if not succeeded:
            self.stop()
            raise RuntimeError(f"UnrealCV request failed: {command}") from value
        return value

    def set_camera_pose(self, x, y, z, pitch, yaw, roll):
        '''Set camera position'''
        x = x * 100
        y = - y * 100
        z = z * 100
        camera_settings = {
            'location': {'x': x, 'y': y, 'z': z},
            'rotation': {'pitch': pitch, 'yaw': -yaw, 'roll': roll}
        }

        self._request('vset /camera/0/location {x} {y} {z}'.format(**camera_settings['location']))
        self._request('vset /camera/1/location {x} {y} {z}'.format(**camera_settings['location']))
        self._request('vset /camera/0/rotation {pitch} {yaw} {roll}'.format(**camera_settings['rotation']))
        self._request('vset /camera/1/rotation {pitch} {yaw} {roll}'.format(**camera_settings['rotation']))
        # print('camera_settings', camera_settings)

    def _camera_init(self):
        '''Camera initialization'''
        time.sleep(2)
        if self.env_name == "env_ue_smallcity":
            # UnrealCV accepts connections before Small City's world starts ticking.
            # Wait on a read-only command before sending the non-idempotent spawn.
            self._request("vget /vplugin/status", timeout_seconds=120)
        self._request('vset /cameras/spawn')
        self._request('vset /camera/1/size 896 896')
        time.sleep(2)
        self.set_camera_pose(150, 400, 15, 0, 0, 0)  # Initial position
        time.sleep(2)

    def get_camera_data(self, camera_type = 'lit'):
        valid_types = {'lit', 'object_mask', 'depth'}
        if camera_type not in valid_types:
            raise ValueError(f"Invalid camera type. Expected one of {valid_types}, but got '{camera_type}'.")

        if camera_type == 'lit':
            data = self._request('vget /camera/1/lit png', timeout_seconds=60)
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        elif camera_type == 'object_mask':
            data = self._request('vget /camera/1/object_mask png', timeout_seconds=60)
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        elif camera_type == 'depth':
            data = self._request('vget /camera/1/depth npy', timeout_seconds=60)
            depth_np = np.load(io.BytesIO(data))
            return depth_np  # Return depth data

    def save_image(self, image_data, file_path):
        cv2.imwrite(file_path, image_data)

    def process_camera_data(self, file_path, camera_type='lit'):
        img = self.get_camera_data(camera_type)
        self.save_image(img, file_path)



class TrajectoryProcessor:
    def __init__(self, ply_folder_path, img_size=896, fov=90.0, img_width=None, img_height=None):
        self.ply_folder_path = ply_folder_path
        self.img_width = int(img_width if img_width is not None else img_size)
        self.img_height = int(img_height if img_height is not None else img_size)
        self.img_size = self.img_width
        self.fov = fov
        self.buildings = [] # 存储点云数据 (numpy array)
        self.id_to_index_map = {}

        # 相机内参矩阵 (假设中心在图像中心)
        # C++: camera_K_ << 448.0, 0.0, 448.0, 0.0, 448.0, 448.0, ...
        # f = 448.0 for 896 image size and 90 deg fov
        f = (self.img_width / 2.0) / math.tan(math.radians(self.fov / 2.0))
        self.fx = f
        self.fy = f
        self.cx = self.img_width / 2.0
        self.cy = self.img_height / 2.0

        self._load_buildings()


    def _load_buildings(self):
        if not os.path.exists(self.ply_folder_path):
            print(f"Error: PLY folder path does not exist: {self.ply_folder_path}")
            return

        # 1. 获取文件列表
        files = []
        valid_exts = {'.ply', '.pcd'}
        for f in os.listdir(self.ply_folder_path):
            ext = os.path.splitext(f)[1]
            if ext in valid_exts:
                files.append(os.path.join(self.ply_folder_path, f))

        # 2. 按文件名排序 (复刻 C++ std::sort)
        files.sort()

        print(f"Found {len(files)} PLY/PCD files")

        # 3. 加载点云
        for i, file_path in enumerate(files):
            try:
                # 使用 Open3D 读取，效率很高
                pcd = o3d.io.read_point_cloud(file_path)
                points = np.asarray(pcd.points)

                if points.shape[0] == 0:
                    self.buildings.append(np.zeros((0, 3)))
                    continue

                # 存储点云数据
                self.buildings.append(points)
                self.id_to_index_map[i] = i

                if (i + 1) % 100 == 0:
                    print(f"Processed {i + 1}/{len(files)} files")

            except Exception as e:
                print(f"Error processing {file_path}: {e}")
                self.buildings.append(np.zeros((0, 3)))

        print(f"Successfully loaded {len(self.buildings)} buildings")

    def get_bbox(self, camera_pos, camera_yaw, landmark_ids):
        """
        完全复刻 C++ getObjMaskbyObj 的逻辑
        """
        camera_pos = np.array(camera_pos)

        # 构建旋转矩阵 R (World -> Camera/Body)
        # C++: Eigen::Quaterniond camera_orientation ...
        # C++: Eigen::Matrix3d R_inv = camera_orientation.toRotationMatrix().transpose();
        # 这里的 camera_yaw 是欧拉角 yaw。
        # 构造旋转矩阵 R (Z轴旋转)
        cos_yaw = math.cos(camera_yaw)
        sin_yaw = math.sin(camera_yaw)

        # R_world_to_body (即 C++ 中的 R_inv)
        # 假设 World 系是 Z-up, X-Forward (ROS standard for navigation usually)
        # Body 系: X-Forward, Y-Left, Z-Up
        R_inv = np.array([
            [cos_yaw, sin_yaw, 0],
            [-sin_yaw, cos_yaw, 0],
            [0, 0, 1]
        ])

        # 按顺序遍历给定的 ID (通常只有一个)
        for target_id in landmark_ids:
            if target_id not in self.id_to_index_map:
                continue

            idx = self.id_to_index_map[target_id]
            points = self.buildings[idx]

            if points.shape[0] == 0:
                continue

            # --- 投影逻辑 (复刻 C++ loop) ---
            # C++: transformed_point = R_inv * (point_3d - camera_pose);
            # Vectorized implementation for speed
            points_local = points - camera_pos
            transformed_points = points_local @ R_inv.T # (N, 3)

            X = transformed_points[:, 0]
            Y = transformed_points[:, 1]
            Z = transformed_points[:, 2]

            # C++ Projection:
            # double u = - (camera_K_(0, 0) * transformed_point(1)) / transformed_point(0) + camera_K_(0, 2);
            # double v = - (camera_K_(1, 1) * transformed_point(2)) / transformed_point(0) + camera_K_(1, 2);

            # 避免除以零
            with np.errstate(divide='ignore', invalid='ignore'):
                u = - (self.fx * Y) / X + self.cx
                v = - (self.fy * Z) / X + self.cy

            # C++ Check:
            # if (u > 0 && u < image_width && v > 0 && v < image_height && transformed_point.x() > 0.1)
            valid_mask = (X > 0.1) & \
                         (u > 0) & (u < self.img_width) & \
                         (v > 0) & (v < self.img_height)

            if not np.any(valid_mask):
                continue

            valid_u = u[valid_mask].astype(np.int32)
            valid_v = v[valid_mask].astype(np.int32)

            # --- 生成 Mask ---
            # C++: cv::Mat mask_image = cv::Mat::zeros(...)
            mask_image = np.zeros((self.img_height, self.img_width), dtype=np.uint8)

            # C++: mask_image.at<cv::Vec3b>(v, u) = color;
            # 这里我们只关心 BBox，所以设为 255 即可
            mask_image[valid_v, valid_u] = 255

            # --- 膨胀 (Dilation) ---
            # C++: int dilation_size = 10;
            # C++: cv::getStructuringElement(..., cv::Size(2 * dilation_size + 1, ...))
            dilation_size = 10
            kernel_size = 2 * dilation_size + 1
            element = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))

            # C++: cv::dilate(mask_image, dilated_mask_image, element);
            dilated_mask_image = cv2.dilate(mask_image, element)

            # --- 计算 BBox ---
            # C++: ObjMask::computeAndRecordBBox() -> cv::findNonZero -> cv::boundingRect
            non_zero_points = cv2.findNonZero(dilated_mask_image)

            if non_zero_points is not None:
                x, y, w, h = cv2.boundingRect(non_zero_points)
                return [x/self.img_width, y/self.img_height, w/self.img_width, h/self.img_height]

        # 未找到任何目标
        return [0/self.img_width, 0/self.img_height, 0/self.img_width, 0/self.img_height]

class SurfaceDistanceChecker:
    """基于目标实例点云计算到建筑表面的最近距离。"""

    def __init__(self, buildings, id_to_index_map):
        self.buildings = buildings
        self.id_to_index_map = id_to_index_map

    @classmethod
    def from_trajectory_processor(cls, processor: TrajectoryProcessor) -> "SurfaceDistanceChecker":
        return cls(processor.buildings, processor.id_to_index_map)

    def distance_to_surface(self, camera_pos, target_id: int) -> float:
        if target_id not in self.id_to_index_map:
            return float("inf")
        idx = self.id_to_index_map[target_id]
        points = self.buildings[idx]
        if points.shape[0] == 0:
            return float("inf")
        camera_pos = np.asarray(camera_pos, dtype=float)
        dists = np.linalg.norm(points - camera_pos[None, :], axis=1)
        if dists.size == 0:
            return float("inf")
        return float(np.min(dists))


class CollisionChecker:
    """基于体素地图的碰撞检测。"""

    def __init__(
        self,
        voxel_map: Optional[VoxelMap] = None,
        sparse_keys: Optional[np.ndarray] = None,
        sparse_size: Optional[np.ndarray] = None,
        sparse_origin: Optional[np.ndarray] = None,
        sparse_voxel_width: Optional[float] = None,
        sparse_dilate_radius_vox: int = 0,
    ):
        self.voxel_map = voxel_map
        self.sparse_keys = sparse_keys
        self.sparse_size = sparse_size
        self.sparse_origin = sparse_origin
        self.sparse_voxel_width = sparse_voxel_width
        self.sparse_dilate_radius_vox = int(max(0, sparse_dilate_radius_vox))

    @staticmethod
    def _pack_keys(idx: np.ndarray, size: np.ndarray) -> np.ndarray:
        sx = int(size[0])
        sy = int(size[1])
        step_z = np.int64(sx) * np.int64(sy)
        return idx[:, 0].astype(np.int64) + idx[:, 1].astype(np.int64) * np.int64(sx) + idx[:, 2].astype(np.int64) * step_z

    @classmethod
    def from_point_clouds(
        cls,
        point_clouds,
        voxel_width: float,
        dilate_radius: float,
    ) -> Optional["CollisionChecker"]:
        all_points = [p for p in point_clouds if isinstance(p, np.ndarray) and p.size > 0]
        if not all_points:
            return None

        points = np.concatenate(all_points, axis=0).astype(float)
        if points.size == 0:
            return None

        min_pt = points.min(axis=0)
        max_pt = points.max(axis=0)

        voxel_width = float(voxel_width)
        if voxel_width <= 0:
            voxel_width = 1.0

        # 先对点云做体素降采样，减少后续索引与稀疏集合内存占用
        downsample_voxel = max(0.5 * voxel_width, 1e-6)
        downsample_idx = np.floor(points / downsample_voxel).astype(np.int64)
        _, unique_ids = np.unique(downsample_idx, axis=0, return_index=True)
        points = points[np.sort(unique_ids)]
        if points.size == 0:
            return None

        min_pt = points.min(axis=0)
        max_pt = points.max(axis=0)

        padding = voxel_width * 2.0
        origin = min_pt - padding
        corner = max_pt + padding
        size = np.ceil((corner - origin) / voxel_width).astype(int)
        size = np.maximum(size, 1)

        idx = ((points - origin) / voxel_width).astype(np.int64)

        valid_mask = (
            (idx[:, 0] >= 0)
            & (idx[:, 1] >= 0)
            & (idx[:, 2] >= 0)
            & (idx[:, 0] < size[0])
            & (idx[:, 1] < size[1])
            & (idx[:, 2] < size[2])
        )
        idx = idx[valid_mask]
        if idx.size == 0:
            return None

        idx = np.unique(idx, axis=0)

        # 大地图时避免创建稠密体素数组（保持 voxel_width 不变）
        max_dense_voxels = int(8e7)
        voxel_count = int(np.prod(size, dtype=np.int64))
        dilate_steps = int(np.ceil(dilate_radius / voxel_width)) if dilate_radius > 0 else 0
        if voxel_count > max_dense_voxels:
            print(f"Voxel count {voxel_count} exceeds threshold {max_dense_voxels}, using sparse representation")
            sparse_keys = cls._pack_keys(idx, size)
            sparse_keys = np.unique(sparse_keys)
            return cls(
                voxel_map=None,
                sparse_keys=sparse_keys,
                sparse_size=size.astype(np.int64),
                sparse_origin=origin,
                sparse_voxel_width=voxel_width,
                sparse_dilate_radius_vox=dilate_steps,
            )

        try:
            vox = VoxelMap(size=size, origin=origin, vox_scale=voxel_width)
        except MemoryError:
            sparse_keys = cls._pack_keys(idx, size)
            sparse_keys = np.unique(sparse_keys)
            return cls(
                voxel_map=None,
                sparse_keys=sparse_keys,
                sparse_size=size.astype(np.int64),
                sparse_origin=origin,
                sparse_voxel_width=voxel_width,
                sparse_dilate_radius_vox=dilate_steps,
            )

        map_size = vox.getSize().astype(int)
        if idx.size > 0:
            step_vec = vox.step
            offsets = (
                idx[:, 0] * int(step_vec[0])
                + idx[:, 1] * int(step_vec[1])
                + idx[:, 2] * int(step_vec[2])
            )
            vox.getVoxels()[offsets] = Occupied

        if dilate_radius > 0:
            r = int(np.ceil(dilate_radius / voxel_width))
            vox.dilate(r)

        return cls(voxel_map=vox)

    def is_collision(self, old_pos, pos) -> bool:
        old_pos = np.asarray(old_pos, dtype=float)
        pos = np.asarray(pos, dtype=float)

        step_size = 0.2
        delta = pos - old_pos
        travel_dist = float(np.linalg.norm(delta))

        if travel_dist <= 1e-9:
            query_points = [old_pos]
        else:
            direction = delta / travel_dist
            distances = np.arange(0.0, travel_dist, step_size, dtype=float)
            query_points = [old_pos + d * direction for d in distances]
            query_points.append(pos)

        for query_pos in query_points:
            if self.voxel_map is not None:
                if bool(self.voxel_map.query(query_pos)):
                    return True
            elif (
                self.sparse_keys is not None
                and self.sparse_size is not None
                and self.sparse_origin is not None
                and self.sparse_voxel_width is not None
            ):
                qidx = ((query_pos - self.sparse_origin) / self.sparse_voxel_width).astype(np.int64)
                r = self.sparse_dilate_radius_vox

                x0 = max(int(qidx[0]) - r, 0)
                y0 = max(int(qidx[1]) - r, 0)
                z0 = max(int(qidx[2]) - r, 0)
                x1 = min(int(qidx[0]) + r, int(self.sparse_size[0]) - 1)
                y1 = min(int(qidx[1]) + r, int(self.sparse_size[1]) - 1)
                z1 = min(int(qidx[2]) + r, int(self.sparse_size[2]) - 1)
                if x0 > x1 or y0 > y1 or z0 > z1:
                    continue

                sx = int(self.sparse_size[0])
                sy = int(self.sparse_size[1])
                step_z = sx * sy
                for z in range(z0, z1 + 1):
                    base_z = z * step_z
                    for y in range(y0, y1 + 1):
                        base = base_z + y * sx
                        start_key = base + x0
                        end_key = base + x1

                        left = np.searchsorted(self.sparse_keys, start_key, side="left")
                        if left < self.sparse_keys.size and self.sparse_keys[left] <= end_key:
                            return True

        return False


class PointCloudCollisionChecker:
    """基于全局点云的碰撞检测。"""

    def __init__(
        self,
        global_points: Optional[np.ndarray] = None,
        global_kdtree: Optional[o3d.geometry.KDTreeFlann] = None,
        scipy_kdtree: Optional[object] = None,
        delta: float = 0.5,
        sample_step: float = 0.2,
        voxel_width: float = 1.0,
    ):
        self.global_points = global_points
        self.global_kdtree = global_kdtree
        self.scipy_kdtree = scipy_kdtree
        self.delta = float(delta)
        self.sample_step = float(sample_step)
        self.voxel_width = float(voxel_width)

    @classmethod
    def from_point_clouds(
        cls,
        point_clouds,
        voxel_width: float,
        dilate_radius: float,
    ) -> Optional["PointCloudCollisionChecker"]:
        all_points = [p for p in point_clouds if isinstance(p, np.ndarray) and p.size > 0]
        if not all_points:
            return None

        points = np.concatenate(all_points, axis=0).astype(np.float32)
        if points.size == 0:
            return None

        voxel_width = float(voxel_width)
        if voxel_width <= 0:
            voxel_width = 1.0

        print(f"PointCloudCollisionChecker: Loaded {points.shape[0]} points")

        scipy_kdtree = None
        global_kdtree = None
        points64 = np.ascontiguousarray(points, dtype=np.float64)
        if cKDTree is not None:
            try:
                scipy_kdtree = cKDTree(points64, compact_nodes=True, balanced_tree=False)
            except Exception:
                scipy_kdtree = None

        if scipy_kdtree is None:
            try:
                global_pcd = o3d.geometry.PointCloud()
                global_pcd.points = o3d.utility.Vector3dVector(points64)
                global_kdtree = o3d.geometry.KDTreeFlann(global_pcd)
            except Exception:
                global_kdtree = None

        # 保持与旧接口一致：沿用 dilate_radius 作为框半径参数
        delta = float(dilate_radius) if float(dilate_radius) > 0 else 0.5
        print(f"Created PointCloudCollisionChecker with {points.shape[0]} points, voxel_width={voxel_width}, delta={delta}")
        return cls(
            global_points=points,
            global_kdtree=global_kdtree,
            scipy_kdtree=scipy_kdtree,
            delta=delta,
            sample_step=voxel_width,
            voxel_width=voxel_width,
        )

    def _visualize_collision_context(
        self,
        old_pos: np.ndarray,
        pos: np.ndarray,
        collision_center: np.ndarray,
        collision_mask: np.ndarray,
        voxel_width: float,
    ) -> None:
        if self.global_points is None or self.global_points.size == 0:
            return

        try:
            points = self.global_points.astype(np.float64)

            colors = np.full((points.shape[0], 3), 0.7, dtype=np.float64)

            cube_half_extent = 15.0
            cube_mask = np.all(np.abs(points - collision_center[None, :]) <= cube_half_extent, axis=1)

            key_mask = collision_mask | cube_mask
            if not np.any(key_mask):
                key_mask = collision_mask.copy()

            key_indices = np.where(key_mask)[0]
            max_vis_points = 200000
            if key_indices.size > max_vis_points:
                sampled = np.random.choice(key_indices, size=max_vis_points, replace=False)
                sampled = np.sort(sampled)
                keep_mask = np.zeros_like(key_mask)
                keep_mask[sampled] = True
                keep_mask[collision_mask] = True
                key_mask = keep_mask

            colors[cube_mask] = np.array([0.2, 0.8, 0.2], dtype=np.float64)
            colors[collision_mask] = np.array([1.0, 0.0, 0.0], dtype=np.float64)

            vis_points = points[key_mask]
            vis_colors = colors[key_mask]

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(vis_points)
            pcd.colors = o3d.utility.Vector3dVector(vis_colors)

            line_set = o3d.geometry.LineSet()
            line_set.points = o3d.utility.Vector3dVector(np.vstack([old_pos, pos]).astype(np.float64))
            line_set.lines = o3d.utility.Vector2iVector(np.array([[0, 1]], dtype=np.int32))
            line_set.colors = o3d.utility.Vector3dVector(np.array([[0.1, 0.3, 1.0]], dtype=np.float64))

            o3d.visualization.draw_geometries(
                [pcd, line_set],
                window_name="Collision Visualization",
                width=1280,
                height=800,
            )
        except Exception as exc:
            print(f"Collision visualization failed: {exc}")

    def is_collision(self, old_pos, pos) -> bool:
        old_pos = np.asarray(old_pos, dtype=float)
        pos = np.asarray(pos, dtype=float)

        if self.global_points is None or self.global_points.size == 0:
            return False

        voxel_width = self.voxel_width if self.voxel_width > 0 else 1.0
        sample_step = 0.5 * voxel_width

        seg = pos - old_pos
        seg_len = float(np.linalg.norm(seg))
        if seg_len <= 1e-9:
            query_points = [old_pos]
        else:
            direction = seg / seg_len
            dists = np.arange(0.0, seg_len, sample_step, dtype=float)
            query_points = [old_pos + d * direction for d in dists]
            query_points.append(pos)

        half_extent = 0.5 * voxel_width
        half_box = np.array([half_extent, half_extent, half_extent], dtype=float)

        if self.scipy_kdtree is not None:
            radius = float(math.sqrt(3.0) * half_extent)
            for query_pos in query_points:
                nn_idx = self.scipy_kdtree.query_ball_point(query_pos, r=radius)
                if len(nn_idx) == 0:
                    continue
                neighbors = self.global_points[np.asarray(nn_idx, dtype=np.int64)]
                if np.any(np.all(np.abs(neighbors - query_pos) <= half_box, axis=1)):
                    # collision_mask = np.all(np.abs(self.global_points - query_pos) <= half_box, axis=1)
                    # self._visualize_collision_context(old_pos, pos, query_pos, collision_mask, voxel_width)
                    return True
            return False

        if self.global_kdtree is not None:
            radius = float(math.sqrt(3.0) * half_extent)
            for query_pos in query_points:
                _, nn_idx, _ = self.global_kdtree.search_radius_vector_3d(query_pos.astype(np.float64), radius)
                if len(nn_idx) == 0:
                    continue
                neighbors = self.global_points[np.asarray(nn_idx, dtype=np.int64)]
                if np.any(np.all(np.abs(neighbors - query_pos) <= half_box, axis=1)):
                    # collision_mask = np.all(np.abs(self.global_points - query_pos) <= half_box, axis=1)
                    # self._visualize_collision_context(old_pos, pos, query_pos, collision_mask, voxel_width)
                    return True
            return False

        for query_pos in query_points:
            inside = np.all(np.abs(self.global_points - query_pos) <= half_box, axis=1)
            if np.any(inside):
                # self._visualize_collision_context(old_pos, pos, query_pos, inside, voxel_width)
                return True

        return False
