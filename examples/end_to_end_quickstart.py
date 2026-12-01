# SPDX-License-Identifier: Apache-2.0
"""End-to-end FPGATrain quickstart: config, runtime training, prediction, and RTL export."""

from __future__ import annotations

from pathlib import Path

from fpgatrain import MLPConfig, SimulatedRuntime, generate_rtl


def main() -> None:
    cfg = MLPConfig()
    cfg.validate()

    with SimulatedRuntime(cfg, backend="python") as rt:
        weights = [((a * 37 + 13) % 256) - 128 for a in range(28)]
        biases = [((a * 19 + 7) % 128) - 64 for a in range(7)]
        rt.load_weights(weights)
        rt.load_biases(biases)

        x = [40, -20, 60, -30]
        y = [80, -40, 20]
        pred = rt.predict(x)
        res = rt.train(x, y)
        print(f"Backend: {res['backend']}")
        print(f"Prediction before step: {pred}")
        print(f"Loss after step: {res['losses'][0]:.6f} (q={res['losses_q'][0]})")
        print(f"Flags: {res['flags']}")

    rtl_out = Path("build/quickstart_rtl")
    manifest_res = generate_rtl(cfg, output_dir=rtl_out)
    print(f"Generated {len(manifest_res['files'])} RTL/core files in {rtl_out}")


if __name__ == "__main__":
    main()
