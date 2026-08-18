/**
 * script.js — Smart Customer Churn AI Frontend
 *
 * Current behaviour:
 *   - Validates the form fields client-side.
 *   - Shows a placeholder message explaining the API is coming in Phase 6.
 *
 * Phase 6 TODO:
 *   Replace the placeholder response with a real fetch() call to the FastAPI
 *   /predict endpoint once the backend is deployed.
 */

"use strict";

const form       = document.getElementById("prediction-form");
const resultArea = document.getElementById("result-area");
const resultCard = document.getElementById("result-card");
const resultLabel= document.getElementById("result-label");
const resultNote = document.getElementById("result-note");

// ─── Validation ─────────────────────────────────────────────────────────────

/**
 * @param {HTMLFormElement} form
 * @returns {{ valid: boolean, data: Object, errors: string[] }}
 */
function validateForm(form) {
  const data = Object.fromEntries(new FormData(form).entries());
  const errors = [];

  const age          = parseFloat(data.age);
  const tenure       = parseFloat(data.tenure);
  const monthlyBill  = parseFloat(data.monthly_bill);
  const supportCalls = parseFloat(data.support_calls);

  if (!data.age || isNaN(age) || age < 0 || age > 120)
    errors.push("Age must be a number between 0 and 120.");

  if (!data.tenure || isNaN(tenure) || tenure < 0)
    errors.push("Tenure must be a non-negative number.");

  if (!data.monthly_bill || isNaN(monthlyBill) || monthlyBill < 0)
    errors.push("Monthly bill must be a non-negative number.");

  if (!data.support_calls || isNaN(supportCalls) || supportCalls < 0)
    errors.push("Support calls must be a non-negative number.");

  return {
    valid: errors.length === 0,
    data: { age, tenure, monthly_bill: monthlyBill, support_calls: supportCalls },
    errors,
  };
}

// ─── Display helpers ─────────────────────────────────────────────────────────

function showResult(type, label, note) {
  resultCard.className = `result-card ${type}`;
  resultLabel.textContent = label;
  resultNote.textContent  = note;
  resultArea.classList.remove("hidden");
}

function showError(message) {
  showResult("pending", "⚠ Validation Error", message);
}

// ─── Phase 6 stub ─────────────────────────────────────────────────────────────

/**
 * Placeholder for the real API call.
 * Replace this entire function in Phase 6 with a real fetch().
 *
 * @param {Object} data — validated customer fields
 * @returns {Promise<void>}
 */
async function submitPrediction(data) {
  // Simulate a brief loading delay to show the UX flow
  await new Promise((r) => setTimeout(r, 600));

  // TODO Phase 6: replace with real API call
  // const response = await fetch("/predict", {
  //   method: "POST",
  //   headers: { "Content-Type": "application/json" },
  //   body: JSON.stringify(data),
  // });
  // const result = await response.json();
  // const churned = result.prediction === 1;
  // showResult(
  //   churned ? "churn" : "no-churn",
  //   churned ? "⚠ High Churn Risk" : "✅ Low Churn Risk",
  //   `Probability: ${(result.probability * 100).toFixed(1)}%  |  Model: ${result.model}`
  // );

  showResult(
    "pending",
    "🔜 API Coming in Phase 6",
    `Fields received — Age: ${data.age}, Tenure: ${data.tenure}, ` +
    `Bill: $${data.monthly_bill}, Calls: ${data.support_calls}. ` +
    "Connect the FastAPI backend to get live predictions."
  );
}

// ─── Event listener ──────────────────────────────────────────────────────────

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  resultArea.classList.add("hidden");

  const { valid, data, errors } = validateForm(form);

  if (!valid) {
    showError(errors.join(" "));
    return;
  }

  const btn = document.getElementById("predict-btn");
  btn.disabled = true;
  btn.textContent = "Predicting…";

  try {
    await submitPrediction(data);
  } catch (err) {
    showResult(
      "pending",
      "⚠ Request Failed",
      "Could not reach the prediction API. Ensure the backend server is running."
    );
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<span class="btn-icon">→</span> Predict Churn Risk';
  }
});
