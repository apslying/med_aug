# Recording the demo video (human step)

The agent cannot record video. Steps (about 5 minutes):

1. Get a T4 shell:
   `srun --partition=gpu --gres=gpu:t4:1 --cpus-per-task=4 --mem=24G --time=00:30:00 --account=132686317110 --pty bash`
2. `module load WebProxy; cd ~/med_aug; export PYTHONPATH=src HF_HOME=/scratch/user/hw987/.cache/huggingface`
3. Start your screen recorder, then run:
   `/scratch/user/hw987/.conda/envs/medaug/bin/python demo/demo.py --prompt "PA chest x-ray with hernia"`
4. Open `demo/demo_output.png` on camera (top: 4 synthetic images; bottom: 4 real test images with tail-class probabilities).
5. Save as `website/assets/demo.mp4` (the website already has a `<video>` slot pointing there; keep it < 10 MB,
   e.g. `ffmpeg -i in.mov -vf scale=1280:-2 -crf 28 website/assets/demo.mp4`).
