# Reproducible headless GPU container for RoboAtomic closed-loop evaluation.
#
# Base image: NVIDIA Isaac Sim 5.1 (adjust tag if your cluster mirrors a custom registry).
# Official RoboDojo assets (~30 GB) are mounted at runtime to /workspace/RoboDojo:
#   docker build -t roboatomic:sim .
#   docker run --rm --gpus all --network host \
#     -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES \
#     -v /path/to/RoboDojo:/workspace/RoboDojo \
#     roboatomic:sim environment/check_native.py --robodojo-root /workspace/RoboDojo

ARG BASE_IMAGE=nvcr.io/nvidia/isaac-sim:5.1.0
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    ACCEPT_EULA=Y \
    OMNI_KIT_ACCEPT_EULA=YES \
    PYTHONDONTWRITEBYTECODE=1 \
    DOJO_BENCH_ROBODOJO_ROOT=/workspace/RoboDojo \
    DOJO_BENCH_SCHEDULES_DIR=/workspace/roboatomic/bench_assets \
    DOJO_BENCH_PROMPT_MODE=full

RUN apt-get update && apt-get install -y --no-install-recommends \
      git git-lfs curl ca-certificates ffmpeg \
      libvulkan1 mesa-vulkan-drivers vulkan-tools \
      libglib2.0-0 libgl1-mesa-glx libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/roboatomic
COPY . /workspace/roboatomic

# Install RoboAtomic CLI + simulation extras into Isaac Sim's Python environment
RUN /isaac-sim/python.sh -m pip install --no-cache-dir --upgrade pip \
    && /isaac-sim/python.sh -m pip install --no-cache-dir -e . -r environment/requirements-sim.txt \
    && /isaac-sim/python.sh -m dojo_bench fetch-assets --dest /workspace/roboatomic/bench_assets \
    && /isaac-sim/python.sh -m dojo_bench validate

ENV DOJO_BENCH_ROBODOJO_PY=/isaac-sim/python.sh \
    PYTHONPATH=/workspace/roboatomic:/workspace/RoboDojo:/workspace/RoboDojo/XPolicyLab

ENTRYPOINT ["/isaac-sim/python.sh"]
CMD ["-m", "dojo_bench", "validate"]
