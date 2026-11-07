/**
 * Client-side utility to synthesize valid PNG images and 16 kHz WAV audio files
 * for instant interactive demonstration in the Detection Center alongside file uploads.
 */

export async function createSamplePortraitFile(isFake: boolean): Promise<File> {
  const canvas = document.createElement("canvas");
  canvas.width = 224;
  canvas.height = 224;
  const ctx = canvas.getContext("2d");

  if (ctx) {
    // Background gradient
    const grad = ctx.createLinearGradient(0, 0, 224, 224);
    grad.addColorStop(0, "#1e293b");
    grad.addColorStop(1, "#0f172a");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 224, 224);

    // Portrait head ellipse
    ctx.fillStyle = isFake ? "#d2997c" : "#c68b6e";
    ctx.beginPath();
    ctx.ellipse(112, 116, 62, 78, 0, 0, Math.PI * 2);
    ctx.fill();

    // Eyes
    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.ellipse(86, 98, 14, 8, 0, 0, Math.PI * 2);
    ctx.ellipse(138, 98, 14, 8, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#1e1b18";
    ctx.beginPath();
    ctx.arc(86, 98, 5, 0, Math.PI * 2);
    ctx.arc(138, 98, 5, 0, Math.PI * 2);
    ctx.fill();

    // Mouth
    ctx.strokeStyle = "#883939";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(112, 142, 20, 0.1 * Math.PI, 0.9 * Math.PI);
    ctx.stroke();

    if (isFake) {
      // Inject synthetic blending mask boundary seam & high-frequency grid artifacts
      ctx.strokeStyle = "#e15ad2";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(46, 46, 132, 132);

      for (let y = 54; y < 170; y += 4) {
        for (let x = 54; x < 170; x += 4) {
          ctx.fillStyle = (x + y) % 8 === 0 ? "rgba(255, 40, 120, 0.18)" : "rgba(40, 220, 255, 0.15)";
          ctx.fillRect(x, y, 2, 2);
        }
      }
    }
  }

  return new Promise<File>((resolve) => {
    canvas.toBlob((blob) => {
      const name = isFake ? "sample_manipulated_deepfake.png" : "sample_authentic_portrait.png";
      resolve(new File([blob || new Blob()], name, { type: "image/png" }));
    }, "image/png");
  });
}

export function createSampleWavFile(isSynthetic: boolean): File {
  const sampleRate = 16000;
  const durationSec = 4;
  const numSamples = sampleRate * durationSec;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeString = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let phase = 0;
  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate;
    let sample = 0;

    if (!isSynthetic) {
      // Natural prosody with dynamic F0 vibrato, syllabic pauses, and rich formant modulation
      const f0 = 135 + 18 * Math.sin(2 * Math.PI * 1.4 * t) + 7 * Math.cos(2 * Math.PI * 3.2 * t);
      phase += (2 * Math.PI * f0) / sampleRate;
      for (let h = 1; h <= 14; h++) {
        const mod = 1 + 0.65 * Math.sin(2 * Math.PI * (0.8 + 0.35 * h) * t);
        sample += (mod / Math.pow(h, 1.15)) * Math.sin(h * phase);
      }
      const env = Math.max(0.06, 0.5 + 0.5 * Math.sin(2 * Math.PI * 3.3 * t));
      const pause = Math.sin(2 * Math.PI * 1.8 * t) > -0.55 ? 1.0 : 0.08;
      sample = (sample * 0.25 + (Math.random() - 0.5) * 0.04) * env * pause;
    } else {
      // Synthetic vocoder speech: rigid monotonic pitch + flat envelope + high-frequency vocoder buzz
      const f0 = 145;
      phase += (2 * Math.PI * f0) / sampleRate;
      for (let h = 1; h <= 10; h++) {
        sample += (1 / Math.pow(h, 1.3)) * Math.sin(h * phase);
      }
      const vocoderBuzz =
        0.42 * Math.sin(2 * Math.PI * 6200 * t) + 0.35 * Math.cos(2 * Math.PI * 7100 * t);
      sample = (sample * 0.28 + vocoderBuzz * 0.25) * 0.85;
    }

    const clamped = Math.max(-1, Math.min(1, sample));
    view.setInt16(44 + i * 2, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
  }

  const name = isSynthetic ? "sample_synthetic_vocoder.wav" : "sample_bonafide_voice.wav";
  return new File([buffer], name, { type: "audio/wav" });
}

