"""Show the formal angular-rate cutoff and actual pitch correction on the same control clock."""
import csv
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import evaluate_pitch_hold_development as stage
from render_getup_self_contact_physical import Scene, configured, plt
from review_roll_landing_net_progress import read_window


def main():
    node = stage.route.read(stage.route.PROJECT)["goal_execution"][stage.KEY]
    src = stage.route.ROOT / node["collection"]
    run = stage.route.read(src, node["collection_sha256"])
    cfg = stage.route.read(stage.PLAN, node["protocol_sha256"])
    notices = stage.route.read(src.parent / "pitch-warnings.json", run["pitch_warnings_sha256"])
    doses = {(r["world"], r["control"]) for r in notices if r["role"] == stage.ROLES[-1]}
    first, last = 380, 450
    worlds = [176, 677]
    names = ["Incumbent", "Original A", "Original B", "Pitch correction"]
    states = []
    rows = []
    from render_getup_self_contact_physical import apply_figure_style
    if apply_figure_style:
        apply_figure_style(sizes=(10, 9, 8))
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
    for role, label in zip(stage.ROLES, names):
        record = dict(prefix=run["prefix"], role=role, branch=run["branches"][role])
        tr = read_window(src.parent, record, worlds, first, last, ("qpos", "angular_velocity", "original_feet"))
        states.append(tr)
        speed = np.linalg.norm(tr["angular_velocity"], axis=-1)
        for i, world in enumerate(worlds):
            axes[i].plot(range(first, last+1), speed[:, i], label=label)
            for j, k in enumerate(range(first, last+1)):
                rows.append(dict(role=role, world=world, state=k, speed_rad_s=speed[j,i],
                                 pitch_rad_s=tr["angular_velocity"][j,i,1],
                                 feet=int(tr["original_feet"][j,i].sum()),
                                 corrected_previous_packet=int(role == stage.ROLES[-1] and (world,k-1) in doses)))
    for axis, world in zip(axes, worlds):
        axis.axhline(cfg["environment"]["criteria"]["angular_speed_max_rad_s"], color=".4", ls=":")
        axis.axvline(401, color=".4", ls="--")
        axis.set_ylabel(f"Scene {world}\nSpeed (rad/s)")
    axes[0].legend(ncol=2, fontsize=8)
    axes[-1].set_xlabel("Control state")
    fig.savefig(stage.REPORT/"angular-speed.png", dpi=160)
    plt.close(fig)
    with (stage.REPORT/"angular-speed.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    model = Scene(configured(cfg).scene, device="cpu").compile()
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation = .51, -13
    path = stage.REPORT/"same-start.mp4"
    output = imageio_ffmpeg.write_frames(str(path), (1280,416), fps=12, codec="libx264")
    output.send(None)
    try:
        with mujoco.Renderer(model, height=144, width=304) as renderer:
            for j,k in enumerate(range(first,last+1)):
                frame = Image.new("RGB",(1280,416),"#172832")
                draw = ImageDraw.Draw(frame)
                for col,tr in enumerate(states):
                    for i,world in enumerate(worlds):
                        x,y = col*320+6,i*208
                        q = tr["qpos"][j,i]
                        data.qpos[:] = q
                        mujoco.mj_forward(model,data)
                        a,b,c,d = q[3:7]
                        cam.azimuth = 90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                        cam.lookat[:] = (q[0],q[1],.085)
                        renderer.update_scene(data,camera=cam)
                        frame.paste(Image.fromarray(renderer.render()),(x,y+24))
                        speed = np.linalg.norm(tr["angular_velocity"][j,i])
                        draw.text((x,y+5),f"{names[col]}  |  Scene {world}   State {k}",fill="white")
                        draw.text((x,y+172),f"Total speed {speed:.3f} rad/s    Feet {int(tr['original_feet'][j,i].sum())}",fill="white")
                        active = col==3 and (world,k-1) in doses
                        draw.text((x,y+188),f"Hold window {int(k>=401)}    Correction {int(active)}",fill="white")
                output.send(frame.tobytes())
    finally:
        output.close()
    frames = imageio_ffmpeg.read_frames(str(path))
    meta = next(frames)
    assert sum(1 for _ in frames)==last-first+1 and meta["fps"]==12
    stage.route.write(stage.REPORT/"video-check.json",dict(worlds=worlds, first=first, last=last,
                      frames=last-first+1, fps=12, sha256=stage.route.sha(path)))


if __name__=="__main__":
    main()
