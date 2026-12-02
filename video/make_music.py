"""Generate an original, copyright-free ambient pad (Cmaj7-Am7-Fmaj7-G) with ffmpeg, and mix it under the no-voice video."""
import subprocess, sys
dur = float(sys.argv[1]) if len(sys.argv) > 1 else 106
chords = [[130.81, 261.63, 329.63, 392.00, 493.88], [110.0, 220.0, 261.63, 329.63, 392.0],
          [87.31, 174.61, 220.0, 261.63, 329.63], [98.0, 196.0, 246.94, 293.66, 392.0]]
L = 4.0  # seconds per chord
def pick(i):
    f = [c[i] for c in chords]
    return f"if(lt(mod(t,{4*L}),{L}),{f[0]},if(lt(mod(t,{4*L}),{2*L}),{f[1]},if(lt(mod(t,{4*L}),{3*L}),{f[2]},{f[3]})))"
env = f"pow(sin(PI*mod(t,{L})/{L}),0.6)"
voices = "+".join(f"{w}*sin(2*PI*({pick(i)})*t)" for i, w in enumerate([0.55, 0.30, 0.22, 0.20, 0.12]))
expr = f"0.22*{env}*({voices})"
af = (f"aecho=0.8:0.85:400|700:0.35|0.25,lowpass=f=2400,afade=t=in:d=2.5,afade=t=out:st={dur-3.5}:d=3.5,volume=0.9")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"aevalsrc='{expr}':s=44100:d={dur}", "-af", af,
                "-c:a", "pcm_s16le", "music.wav"], check=True)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "rating-lab-demo-novoice.mp4", "-i", "music.wav", "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "rating-lab-demo-music.mp4"], check=True)
print("ok")
