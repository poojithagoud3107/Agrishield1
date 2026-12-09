/**
 * Agricultural Decision Support System Client-Side Interactions & Agri AI Assistant
 */

document.addEventListener("DOMContentLoaded", function () {
  // 1. Client-side quick-fill presets for demonstration / testing
  const presets = {
    rice: {
      n: 90,
      p: 42,
      k: 43,
      temperature: 21.0,
      humidity: 82.0,
      ph: 6.5,
      rainfall: 202.0,
      soil_type: "Clayey",
      moisture: 45.0,
      crop_type: "Paddy"
    },
    cotton: {
      n: 118,
      p: 45,
      k: 22,
      temperature: 24.5,
      humidity: 78.0,
      ph: 6.8,
      rainfall: 80.0,
      soil_type: "Black",
      moisture: 35.0,
      crop_type: "Cotton"
    },
    maize: {
      n: 75,
      p: 48,
      k: 20,
      temperature: 23.0,
      humidity: 65.0,
      ph: 6.2,
      rainfall: 95.0,
      soil_type: "Loamy",
      moisture: 40.0,
      crop_type: "Maize"
    }
  };

  const loadPresetBtn = document.getElementById("load-preset-btn");
  if (loadPresetBtn) {
    loadPresetBtn.addEventListener("change", function (e) {
      const selected = e.target.value;
      if (!selected || !presets[selected]) return;

      const data = presets[selected];
      for (const [key, val] of Object.entries(data)) {
        const el = document.getElementById(key);
        if (el) {
          el.value = val;
        }
      }
    });
  }

  // 2. Client-side form validation before submitting
  const form = document.getElementById("prediction-form");
  if (form) {
    form.addEventListener("submit", function (e) {
      const inputs = form.querySelectorAll("input[type=number]");
      let hasError = false;

      inputs.forEach(function (inp) {
        const val = parseFloat(inp.value);
        const min = parseFloat(inp.min);
        const max = parseFloat(inp.max);

        if (isNaN(val) || val < min || val > max) {
          inp.classList.add("is-invalid");
          hasError = true;
        } else {
          inp.classList.remove("is-invalid");
        }
      });

      if (hasError) {
        e.preventDefault();
        const msg = form.dataset.rangeAlert || "Please ensure all numeric parameters are within the valid agronomic boundary ranges indicated.";
        alert(msg);
      }
    });
  }

  // 3. Agri Personal Multilingual AI Chatbot Drawer
  const agriFab = document.getElementById("agri-fab");
  const agriDrawer = document.getElementById("agri-chat-drawer");
  const agriClose = document.getElementById("agri-chat-close");
  const agriForm = document.getElementById("agri-chat-form");
  const agriInput = document.getElementById("agri-chat-input");
  const agriMessages = document.getElementById("agri-chat-messages");
  const agriChips = document.querySelectorAll(".agri-chip");

  function openAgriChat() {
    if (!agriDrawer) return;
    agriDrawer.classList.remove("d-none");
    if (agriInput) agriInput.focus();
  }

  function closeAgriChat() {
    if (!agriDrawer) return;
    agriDrawer.classList.add("d-none");
  }

  window.openAgriChat = openAgriChat;

  if (agriFab && agriDrawer) {
    agriFab.addEventListener("click", function () {
      if (agriDrawer.classList.contains("d-none")) {
        openAgriChat();
      } else {
        closeAgriChat();
      }
    });
  }

  if (agriClose) {
    agriClose.addEventListener("click", closeAgriChat);
  }

  function appendChatMessage(text, isUser) {
    if (!agriMessages) return;
    const bubble = document.createElement("div");
    bubble.className = "agri-msg " + (isUser ? "agri-msg-user" : "agri-msg-bot");
    bubble.textContent = text;
    agriMessages.appendChild(bubble);
    agriMessages.scrollTop = agriMessages.scrollHeight;
  }

  async function sendToAgri(messageText) {
    const trimmed = messageText.trim();
    if (!trimmed) return;

    appendChatMessage(trimmed, true);
    if (agriInput) agriInput.value = "";

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: trimmed })
      });
      if (!resp.ok) {
        appendChatMessage("Unable to reach Agri assistant right now.", false);
        return;
      }
      const data = await resp.json();
      appendChatMessage(data.reply || "...", false);
    } catch (err) {
      appendChatMessage("Connection error while contacting Agri.", false);
    }
  }

  if (agriForm && agriInput) {
    agriForm.addEventListener("submit", function (e) {
      e.preventDefault();
      sendToAgri(agriInput.value);
    });
  }

  agriChips.forEach(function (chip) {
    chip.addEventListener("click", function () {
      const promptText = chip.dataset.prompt || chip.textContent;
      sendToAgri(promptText);
    });
  });

  // Optional hero trigger button
  const heroAgriBtn = document.getElementById("hero-open-agri");
  if (heroAgriBtn) {
    heroAgriBtn.addEventListener("click", openAgriChat);
  }
});
