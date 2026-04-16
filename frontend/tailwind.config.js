/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        panel: "#11131b",
        panelAlt: "#171b24",
        outline: "#2b3345",
        accent: "#2ad4ff",
        gold: "#f5b949",
        success: "#38d17a",
        danger: "#ff6b6b",
        info: "#5aa9ff",
        ink: "#f6f7fb",
        muted: "#98a1b5",
      },
      boxShadow: {
        glow: "0 0 0 1px rgba(42, 212, 255, 0.18), 0 22px 60px rgba(0, 0, 0, 0.35)",
      },
      backgroundImage: {
        "hero-grid":
          "linear-gradient(rgba(255,255,255,0.06) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.06) 1px, transparent 1px)",
      },
      fontFamily: {
        display: ['"Space Grotesk"', "sans-serif"],
        body: ['"Plus Jakarta Sans"', "sans-serif"],
      },
    },
  },
  plugins: [],
};
