/** The rate that TinyASR needs. */
export const RATE = 16000;

/** One of the recordings of this page: 16-bit samples. */
export async function sound(name: string): Promise<Float32Array> {
  const response = await fetch(new URL(`/${name}.pcm`, self.location.origin));
  if (!response.ok) throw new Error(`the recording ${name} is missing.`);
  return Float32Array.from(new Int16Array(await response.arrayBuffer()), (sample) => sample / 32768);
}
