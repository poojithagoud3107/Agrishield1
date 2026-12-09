/**
 * Agricultural Decision Support System Client-Side Interactions
 */

document.addEventListener("DOMContentLoaded", function () {
  // Client-side quick-fill presets for demonstration / testing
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

  // Client-side form validation before submitting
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
});
