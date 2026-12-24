// Reads a photo into upright RGBA pixels. Shared by the page and the parity run.

const MAX_SIDE = 2048; // larger photos are scaled down first, to fit in a phone's memory

export async function readPhoto(blob) {
  // EXIF rotation is applied. Color profiles are not: Pillow ignores them, so the models
  // were trained, and the gallery embedded, on unconverted pixels.
  const bitmap = await createImageBitmap(blob, { imageOrientation: "from-image", colorSpaceConversion: "none" });
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const g = canvas.getContext("2d", { willReadFrequently: true });
  g.fillStyle = "#fff"; // behind transparent images
  g.fillRect(0, 0, canvas.width, canvas.height);
  g.imageSmoothingQuality = "high";
  g.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const { data } = g.getImageData(0, 0, canvas.width, canvas.height);
  return { canvas, rgba: data, w: canvas.width, h: canvas.height };
}
