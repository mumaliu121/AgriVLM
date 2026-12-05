/* AgriVLM 前端逻辑 */
// 同源部署（FastAPI 静态挂载）时留空；nginx 3000 端口时指向本机 8000
const API_BASE =
  window.AGRIVLM_API ?? (location.port === "3000" ? "http://localhost:8000" : "");

// 图片预览
document.getElementById("image").addEventListener("change", (e) => {
  const file = e.target.files[0];
  const preview = document.getElementById("preview");
  if (file) {
    const reader = new FileReader();
    reader.onload = (ev) => {
      preview.innerHTML = `<img src="${ev.target.result}" alt="预览" />`;
    };
    reader.readAsDataURL(file);
  }
});

// 诊断表单
document.getElementById("diagnoseForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = document.getElementById("image").files[0];
  const crop = document.getElementById("crop").value;
  const desc = document.getElementById("desc").value;

  if (!file) {
    alert("请上传一张照片");
    return;
  }

  const btn = e.target.querySelector("button");
  btn.disabled = true;
  btn.textContent = "诊断中…";

  const formData = new FormData();
  formData.append("image", file);
  formData.append("crop", crop);
  formData.append("description", desc);

  try {
    const resp = await fetch(`${API_BASE}/api/v1/diagnose`, {
      method: "POST",
      body: formData,
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    showResult(data);
  } catch (err) {
    alert(`诊断失败: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "开始诊断";
  }
});

function showResult(data) {
  const result = document.getElementById("result");
  result.style.display = "block";

  document.getElementById("diag-text").textContent = data.diagnosis || "—";
  document.getElementById("conf-text").textContent =
    data.confidence != null ? `${(data.confidence * 100).toFixed(1)}%` : "—";
  document.getElementById("treat-text").textContent =
    (data.treatment || []).join("；") || "—";

  const safety = data.safety || {};
  document.getElementById("safety-text").textContent = safety.warning ||
    `${safety.pesticide_name || "无"} ${safety.dosage || ""}` || "—";

  document.getElementById("risk-text").textContent = data.risk_level || "—";

  const evidence = data.evidence || [];
  document.getElementById("evidence-row").style.display = evidence.length ? "flex" : "none";
  document.getElementById("evidence-text").textContent = evidence.join("；");

  document.getElementById("latency-text").textContent =
    data.latency_ms != null ? `${Math.round(data.latency_ms)} ms` : "—";

  const followUp = data.follow_up || [];
  document.getElementById("follow-up-row").style.display =
    followUp.length ? "flex" : "none";
  document.getElementById("follow-text").textContent = followUp.join("；");
}

// 农技问答
document.getElementById("qaForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = document.getElementById("qa-input").value;

  const btn = e.target.querySelector("button");
  btn.disabled = true;

  const resp = await fetch(`${API_BASE}/api/v1/qa`, {
    method: "POST",
    body: (() => {
      const fd = new FormData();
      fd.append("description", question);
      return fd;
    })(),
  });

  if (!resp.ok) {
    alert("问答失败");
    btn.disabled = false;
    return;
  }

  const data = await resp.json();
  const qaResult = document.getElementById("qa-result");
  qaResult.style.display = "block";
  document.getElementById("qa-answer").textContent = data.diagnosis || "—";

  btn.disabled = false;
});
