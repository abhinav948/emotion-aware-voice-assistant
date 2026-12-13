/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: false, // MediaPipe + LiveKit connections must not double-mount in dev
  async headers() {
    return [
      {
        source: "/(.*)",
        headers: [{ key: "Permissions-Policy", value: "camera=(self), microphone=(self)" }],
      },
    ];
  },
};
export default nextConfig;
