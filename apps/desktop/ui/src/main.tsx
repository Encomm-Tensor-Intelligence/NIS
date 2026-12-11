import React from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "@fontsource-variable/inter/index.css";
import "@fontsource-variable/manrope/index.css";
import "./styles.css";
import "./studio.css";

createRoot(document.getElementById("root")!).render(<App />);
