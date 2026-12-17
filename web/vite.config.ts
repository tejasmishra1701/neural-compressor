import { defineConfig } from "vite";

// base "./" makes every URL relative, so the built site works from any folder
// (GitHub Pages serves it under /<repository>/).
export default defineConfig({
  base: "./",
  server: { port: 5183, strictPort: true },
});
