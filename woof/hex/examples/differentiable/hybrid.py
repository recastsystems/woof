# SPDX-License-Identifier: Apache-2.0
"""Experimental local hillclimb checkpoints and differentiable regional forecasts."""
import argparse
import json
from pathlib import Path


def weather_next(args, model):
    from datetime import datetime, timezone
    import math
    import numpy as np
    from netCDF4 import Dataset
    import torch
    from transformers import WeatherNext2FeatureExtractor, WeatherNext2ForWeatherForecasting
    from woof.hex.torch_bridge.remap import StateMap
    from woof.hex.torch_bridge.weather import STEP_SECONDS, WeatherGrid, WeatherNextStep
    from woof.hex.torch_bridge.training.station_loss import match, station_loss

    torch.manual_seed(args.seed)
    with Dataset(args.init) as ds:
        ds.set_auto_maskandscale(False)
        raw = ds["xtime"][0].tobytes().decode("ascii").rstrip("\x00 ")
        valid = datetime.strptime(raw.replace("T","_"), "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)
    seconds = args.steps * args.dt
    if args.obs:
        unit = json.loads(args.obs.read_text(encoding="utf-8")).get("unit","hours")
        factor = {"hours":3600, "minutes":60, "seconds":1}.get(unit)
        if not factor or seconds % factor:
            raise ValueError("station time units must represent the forecast lead exactly")
        rows = match(args.init, args.obs, lead=int(seconds/factor))

    extract = WeatherNext2FeatureExtractor.from_pretrained(args.model, local_files_only=True)
    degrees = {181:1.,721:.25}[extract.grid_latitudes]
    grid = WeatherGrid.weathernext(degrees,device="cuda")
    mapping = StateMap(grid,model.geometry.mesh)

    def load(hour, name):
        data = np.load(args.frames / f"{hour}-{name}.npy", allow_pickle=False)
        return torch.as_tensor(data, device="cuda", dtype=torch.float32)

    variables = [k for k in extract.input_variables if k not in (*extract.static_variables,*extract.forcing_variables)]
    previous, current = ({k:load(hour,k)[None] for k in variables} for hour in (0,6))
    fixed = {k:load(0,k) for k in extract.static_variables}
    network = WeatherNext2ForWeatherForecasting.from_pretrained(args.model,local_files_only=True)
    network = network.to("cuda").eval().requires_grad_(False)
    network.head.requires_grad_(True)
    noise = extract.sample_noise(1,device="cuda")
    step = WeatherNextStep(network,extract,previous,fixed,noise)

    def evaluate():
        frame = step(current,int(valid.timestamp())-STEP_SECONDS)
        x = model.map_frame(mapping,frame,fraction=args.fraction)
        native = model.layer.initial()
        torch.cuda.empty_cache()
        # A short refinement, with the mapped exterior phased in over the window.
        out = model(x,boundaries=[(0.,native),(seconds,x)])
        s = out.surface
        if args.obs:
            state = model.geometry.physical(out.prediction)
            return station_loss({"t2m":s["t2m"],"q2":s["q2m"],"surface_pressure":state["surface_pressure"]}, rows)
        return s["t2m"][model.geometry.mesh.ring==0].double().mean()

    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        loss = evaluate()
    torch.cuda.empty_cache()
    loss.backward()
    norm = math.sqrt(sum(p.grad.double().square().sum().item() for p in network.head.parameters()
                         if p.grad is not None))
    missing = model.layer.native.metrics["kernels_without_rule"]
    if not math.isfinite(norm) or not norm or missing:
        raise RuntimeError(f"forecast head gradient norm {norm}, missing rules {missing}")
    import woof.hex
    import transformers
    print(json.dumps({"hex": woof.hex.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
                      "gpu": torch.cuda.get_device_name(), "precision": "float32",
                      "peak_torch_mib": torch.cuda.max_memory_allocated()/2**20,
                      "valid_start":valid.isoformat(),"degrees":degrees,"steps":args.steps,
                      "cells":model.layer.native.n_cells,"loss":loss.item(),"head_gradient_norm":norm,
                      "stations":len(rows) if args.obs else None,"missing_rules":missing,
                      "head_parameters":sum(p.numel() for p in network.head.parameters())},allow_nan=False), flush=True)
    if args.check_gradient is not None:
        import cupy
        import gc
        # The backward has finished. Keeping its scalar attached holds
        # native checkpoints alive during the next attention pass.
        reference = loss.item()
        del loss
        gc.collect()
        with torch.no_grad():
            # Move along the unit gradient. Its inner product with the gradient
            # is the norm above. Always start from the same weights and noise.
            params = [(p, p.clone(), p.grad/norm) for p in network.head.parameters() if p.grad is not None]
            def displaced(amount):
                # The two allocators cannot recycle one another's blocks.
                # Release unused physical snapshots before the next AI step.
                cupy.get_default_memory_pool().free_all_blocks()
                torch.cuda.empty_cache()
                for param, original, direction in params:
                    param.copy_(original + amount * direction)
                return evaluate().item()
            try:
                previous_remainder = None
                for amount in (args.check_gradient, args.check_gradient/2, args.check_gradient/4):
                    plus, minus = displaced(amount), displaced(-amount)
                    fd = (plus - minus) / (2 * amount)
                    rest = abs(plus - reference - amount * norm)
                    print(json.dumps({"step": amount, "plus": plus, "minus": minus,
                                      "centered": fd, "adjoint": norm, "relative_error": abs(fd-norm)/norm,
                                      "taylor_remainder": rest,
                                      "ratio": previous_remainder / rest if previous_remainder and rest else None},
                                     allow_nan=False), flush=True)
                    previous_remainder = rest
            finally:
                for param, original, _ in params:
                    param.copy_(original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    pack = modes.add_parser("pack", help="bundle a recipe and its registered weights, then reopen it")
    source = pack.add_mutually_exclusive_group()
    source.add_argument("--recipe", default="default", help="hillclimb recipe JSON or default")
    source.add_argument("--training", type=Path, help="local training folder with recipe, manifest and weights")
    pack.add_argument("--root", type=Path, help="benchmark root with the registered models")
    pack.add_argument("--out", type=Path, required=True, help="new or empty model folder")
    run = argparse.ArgumentParser(add_help=False)
    run.add_argument("--grid", type=Path, required=True, help="limited-area grid.nc")
    run.add_argument("--init", type=Path, required=True, help="matching full MPAS regional cold start")
    run.add_argument("--dt", type=float, required=True, help="model step in seconds")
    run.add_argument("--steps", type=int, default=2)
    run.add_argument("--segment-steps", type=int, help="recompute this many steps per reverse segment")
    run.add_argument("--cache-mib", type=int, help="keep launch snapshots past this device budget on the host")
    run.add_argument("--fraction", type=float, default=.1, help="AI blend fraction in [0, 1]")
    wn = modes.add_parser("weathernext", parents=[run], help="backpropagate a Hex loss to a local WeatherNext 2 head")
    wn.add_argument("--model", type=Path, required=True, help="local Transformers WeatherNext 2 model and processor")
    wn.add_argument("--frames", type=Path, required=True, help="directory of 0-NAME.npy and 6-NAME.npy arrays")
    wn.add_argument("--obs", type=Path, help="optional station JSON with reports at the final lead")
    wn.add_argument("--seed", type=int, default=305, help="fixed draw for one ensemble member")
    wn.add_argument("--check-gradient", type=float, metavar="STEP",
                    help="six more forecasts for centered differences along the normalized head gradient")
    run = modes.add_parser("regional", parents=[run], help="differentiate 2 m temperature through a regional moist forecast")
    run.add_argument("--ai-frame", type=Path, help="optional physical fields in NPZ, names and axes as in WeatherGrid")
    run.add_argument("--degrees", type=float, choices=(.25,1.), default=1.)
    args = parser.parse_args()
    from woof.hex.torch_bridge import HexConfig, HexForWeatherForecasting as Hex
    if args.mode == "pack":
        if args.training and args.root:
            parser.error("--training reads the local files directly. Omit --root")
        model = Hex.from_training(args.training) if args.training else Hex.from_recipe(args.recipe, root=args.root)
        model.save_pretrained(args.out)
        restored = Hex.from_pretrained(args.out)
        print(json.dumps({"recipe_id":restored.recipe.recipe_id,
                          "parameters":sum(p.numel() for p in restored.parameters()),
                          "config":restored.config.to_dict()},indent=2))
        return
    import numpy as np
    import torch
    from woof.hex.torch_bridge.remap import StateMap
    from woof.hex.torch_bridge.weather import T, WeatherGrid

    if args.mode == "weathernext" and args.check_gradient is not None:
        if not 0 < args.check_gradient < float("inf"):
            parser.error("--check-gradient needs a finite positive perturbation")
    if not 0 <= args.fraction <= 1:
        parser.error("--fraction must be in [0, 1]")
    if (args.mode == "weathernext" or args.ai_frame) and args.fraction == 0:
        parser.error("--fraction must be positive for a gradient to the AI forecast")
    cfg = HexConfig(physics="regional-surface",dt_seconds=args.dt,steps=args.steps,
                    segment_steps=args.segment_steps,offload=args.segment_steps is not None)
    model = Hex(cfg).bind_regional(args.grid,args.init,cache_mib=args.cache_mib)
    try:
        if args.mode == "weathernext":
            return weather_next(args, model)
        delta = torch.zeros((),device="cuda",requires_grad=True)
        if args.ai_frame:
            grid = WeatherGrid.weathernext(args.degrees,device=delta.device)
            mapping = StateMap(grid,model.geometry.mesh)
            with np.load(args.ai_frame,allow_pickle=False) as values:
                frame = {k:torch.as_tensor(v,device=delta.device,dtype=torch.float32) for k,v in values.items()}
            frame[T] = frame[T]+delta
            x = model.map_frame(mapping,frame,fraction=args.fraction)
        else:
            x = model.layer.initial()
            x["rho_theta"] = x["rho_theta"] + x["rho"]*delta
        output = model(x)
        live = model.geometry.mesh.ring == 0
        mean = output.surface["t2m"][live].mean()
        mean.backward()
        print(json.dumps({"t2m_K":mean.item(),"derivative":delta.grad.item(),
                          "input":"AI temperature" if args.ai_frame else "coupled potential temperature",
                          "steps":args.steps,"cells":model.layer.native.n_cells,
                          "missing_rules":model.layer.native.metrics["kernels_without_rule"]},allow_nan=False))
    finally:
        model.close()


if __name__ == "__main__":
    main()
