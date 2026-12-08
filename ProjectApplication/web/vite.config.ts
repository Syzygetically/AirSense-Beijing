import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

export default defineConfig({
  root: fileURLToPath(new URL(".", import.meta.url)),
  base: "./",
  // exported day files are data, not source`
  server: { watch: { ignored: ["**/public/data/days/**"] } },
  build: { target: "es2022", sourcemap: true },
});