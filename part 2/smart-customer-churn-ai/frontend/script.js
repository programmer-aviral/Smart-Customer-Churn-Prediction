/**
 * Smart Customer Churn AI — frontend starter script (Phase 6).
 *
 * This form is wired to call a FastAPI backend at /predict. It does NOT
 * fabricate predictions locally. Until the API is running and a model
 * has been trained, submitting the form will show a clear status
 * message instead of a fake result.
 */

const API_BASE_URL = "http://127.0.0.1:8000";

const form = document.getElementById("churn-prediction-form");
const resultText = document.getElementById("prediction-result-text");

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const payload = {
    age: Number(document.getElementById("age-input").value),
    tenure: Number(document.getElementById("tenure-input").value),
    monthly_bill: Number(document.getElementById("monthly-bill-input").value),
    support_calls: Number(document.getElementById("support-calls-input").value),
  };

  resultText.textContent = "Requesting prediction...";

  try {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const errorBody = await response.json().catch(() => ({}));
      throw new Error(errorBody.detail || `Request failed (${response.status})`);
    }

    const data = await response.json();
    const label = data.churn_prediction === 1 ? "likely to churn" : "not likely to churn";
    const probabilityPercent = (data.churn_probability * 100).toFixed(1);

    resultText.textContent =
      `Prediction: customer is ${label} ` +
      `(churn probability: ${probabilityPercent}%).`;
  } catch (error) {
    resultText.textContent =
      "Prediction unavailable: " +
      error.message +
      ". Make sure the API is running and a model has been trained " +
      "(see README.md).";
  }
});
