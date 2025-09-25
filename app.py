import gradio as gr
import subprocess
import os
import librosa
import soundfile as sf
import tempfile
import shutil

def separate_and_transpose(youtube_url, song_name, transpose_value):
    with tempfile.TemporaryDirectory() as tmpdir:
        # Define paths
        original_audio_path = os.path.join(tmpdir, "original.wav")
        output_dir = os.path.join(tmpdir, "separated")

        # Download audio from YouTube
        download_command = f"yt-dlp -x --audio-format wav -o '{original_audio_path}' -- '{youtube_url}'"
        try:
            subprocess.run(download_command, shell=True, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise gr.Error(f"Error downloading audio from YouTube: {e.stderr}")

        # Separate vocals using demucs with --two-stems=vocals to get the instrumental
        separate_command = f"python3 -m demucs.separate -n htdemucs_ft --two-stems=vocals -o '{output_dir}' -- '{original_audio_path}'"
        try:
            subprocess.run(separate_command, shell=True, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise gr.Error(f"Error separating vocals: {e.stderr}")

        # Path to the instrumental track
        # demucs creates a subdirectory named after the input file
        base_separated_path = os.path.join(output_dir, "htdemucs_ft")
        instrumental_dir = os.path.join(base_separated_path, "original")
        instrumental_path = os.path.join(instrumental_dir, "no_vocals.wav")

        if not os.path.exists(instrumental_path):
             raise gr.Error(f"Could not find the instrumental file at {instrumental_path}. Please check the demucs output.")

        # Transpose the instrumental track
        y, sr = librosa.load(instrumental_path, sr=None)
        y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=transpose_value)

        # Output file name
        output_filename = f"{song_name}_伴奏_{transpose_value}.wav"

        sf.write(output_filename, y_shifted, sr)

        return output_filename

iface = gr.Interface(
    fn=separate_and_transpose,
    inputs=[
        gr.Textbox(label="YouTube 網址 (YouTube URL)"),
        gr.Textbox(label="歌名 (Song Name)"),
        gr.Slider(-12, 12, value=0, step=1, label="移調 (Transpose)")
    ],
    outputs=gr.File(label="下載伴奏 (Download Instrumental)"),
    title="音樂伴奏提取器 (Vocal Remover)",
    description="輸入YouTube網址、歌名和移調值，即可提取伴奏並調整音高。"
)

if __name__ == "__main__":
    iface.launch()