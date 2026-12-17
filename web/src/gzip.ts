/** Size of `data` after the browser's own gzip, or null where the browser has
 *  no CompressionStream. The level is the browser's choice (not gzip -9). */
export async function gzipSize(data: Uint8Array): Promise<number | null> {
  if (typeof CompressionStream === "undefined") return null;
  const stream = new Blob([data as BlobPart]).stream().pipeThrough(new CompressionStream("gzip"));
  return (await new Response(stream).arrayBuffer()).byteLength;
}
