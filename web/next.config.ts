import type { NextConfig } from "next";

// Static export: the build writes plain files to web/out; there is no server.
const config: NextConfig = { output: "export" };

export default config;
