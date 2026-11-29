# SPDX-License-Identifier: Apache-2.0
FROM verilator/verilator:latest

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    git \
    iverilog \
    make \
    python3 \
    python3-dev \
    python3-pip \
    && ln -sf /usr/bin/python3 /usr/local/bin/python \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --break-system-packages \
    "numpy>=1.24" \
    "pyyaml>=6.0" \
    "typer>=0.12" \
    "pytest>=8.0" \
    "ruff>=0.6.0" \
    "mypy>=1.10" \
    "cocotb>=1.9" \
    "fusesoc>=2.3"

ENTRYPOINT []
WORKDIR /work
