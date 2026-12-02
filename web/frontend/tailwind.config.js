/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        brand: {
          50: "#eef7ff",
          100: "#d9ecff",
          400: "#38bdf8",
          500: "#0ea5e9",
          600: "#2563eb",
          700: "#4f46e5",
          violet: "#7c3aed",
          navy: "#0b1120",
          "navy-elevated": "#111b33",
        },
      },
      boxShadow: {
        card: "0 1px 3px 0 rgba(15, 23, 42, 0.06), 0 1px 2px -1px rgba(15, 23, 42, 0.04)",
        glow: "0 8px 24px -6px rgba(37, 99, 235, 0.35)",
      },
    },
  },
  plugins: [],
};
