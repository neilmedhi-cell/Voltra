// VOLTRA Frontend Logic

const API_BASE = "http://localhost:8000";

// Tab Switching
function switchTab(scenario) {
    document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
    document.querySelectorAll('.tool-section').forEach(sec => sec.classList.remove('active'));

    event.target.classList.add('active');
    document.getElementById(`${scenario}-section`).classList.add('active');
}

// Form Integrations
document.getElementById('fuse-form').onsubmit = (e) => handleSizing(e, 'fuse', '/size/fuse');
document.getElementById('wire-form').onsubmit = (e) => handleSizing(e, 'wire', '/size/wire');
document.getElementById('fault-form').onsubmit = (e) => handleSizing(e, 'fault', '/diagnose/fault');

async function handleSizing(e, scenario, endpoint) {
    e.preventDefault();
    const resultDiv = document.getElementById(`${scenario}-result`);
    // Convert numeric fields and handle checkboxes
    const data = {};
    for (let element of e.target.elements) {
        if (!element.name) continue;
        if (element.type === 'checkbox') {
            data[element.name] = element.checked;
        } else if (!isNaN(element.value) && element.value !== "") {
            data[element.name] = parseFloat(element.value);
        } else {
            data[element.name] = element.value;
        }
    }

    // Loading state
    resultDiv.innerHTML = '<div class="result-placeholder">Processing through Voltra Engines...</div>';

    try {
        const resp = await fetch(API_BASE + endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });

        if (!resp.ok) throw new Error("Backend connection failed");

        const result = await resp.json();
        renderResult(scenario, result);
    } catch (err) {
        resultDiv.innerHTML = `<div class="notes" style="background: rgba(239, 68, 68, 0.1); color: var(--danger);">Error: ${err.message}. Ensure backend is running at ${API_BASE}</div>`;
    }
}

function renderResult(scenario, data) {
    const container = document.getElementById(`${scenario}-result`);
    let html = '';

    if (scenario === 'fuse') {
        html = `
            <h2><i data-lucide="shield-check"></i> Analysis Result</h2>
            <div class="metric">
                <div class="metric-label">Recommended Breaker</div>
                <div class="metric-value">${data.recommended_A ? data.recommended_A + 'A' : 'OVERLOAD'}</div>
            </div>
            <div class="grid-layout" style="gap: 10px;">
                <div class="metric">
                    <div class="metric-label">Load Current</div>
                    <div class="metric-value" style="font-size: 1.1rem;">${data.I_load_A}A</div>
                </div>
                <div class="metric">
                    <div class="metric-label">Utilization</div>
                    <div class="metric-value" style="font-size: 1.1rem; color: ${data.utilization_pct > 80 ? 'var(--warning)' : 'var(--success)'}">${data.utilization_pct}%</div>
                </div>
            </div>
            ${renderML(data)}
            <div class="notes">${data.notes}</div>
        `;
    } else if (scenario === 'wire') {
        html = `
            <h2><i data-lucide="zap"></i> Sizing Result</h2>
            <div class="metric">
                <div class="metric-label">Wire Cross Section</div>
                <div class="metric-value">${data.recommended_mm2 ? data.recommended_mm2 + 'mm²' : 'NO FIT'}</div>
            </div>
            <div class="grid-layout" style="gap: 10px;">
                <div class="metric">
                    <div class="metric-label">Voltage Drop</div>
                    <div class="metric-value" style="font-size: 1.1rem;">${data.v_drop_pct}%</div>
                </div>
                <div class="metric">
                    <div class="metric-label">Power Loss</div>
                    <div class="metric-value" style="font-size: 1.1rem;">${data.power_loss_w}W</div>
                </div>
            </div>
            ${renderML(data)}
            <div class="notes">${data.notes}</div>
        `;
    } else { // Fault
        html = `
            <h2><i data-lucide="alert-triangle"></i> Diagnosis Report</h2>
            <div class="metric">
                <div class="metric-label">Primary Suspect</div>
                <div class="metric-value" style="color: var(--accent-purple); text-transform: capitalize;">${data.top_fault.replace('_', ' ')}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Safety Status</div>
                <div class="metric-value" style="font-size: 1.1rem; color: ${data.is_safe_to_proceed ? 'var(--success)' : 'var(--danger)'}">
                    ${data.is_safe_to_proceed ? 'SAFE TO INSPECT' : 'GROUND FAULT HAZARD'}
                </div>
            </div>
            ${renderML(data)}
            <div class="notes">${data.notes}</div>
        `;
    }

    container.innerHTML = html;
    lucide.createIcons();
}

function renderML(data) {
    if (data.ml_score === null) return '';

    return `
        <div class="ai-brief">
            <span class="ai-tag">VOLTRA SURROGATE INTELLIGENCE</span>
            <div style="font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 0.5rem;">The ML model predicts a score of <strong>${data.ml_score}</strong> with confidence range [${data.confidence_low}, ${data.confidence_high}]</div>
            <div class="confidence-meter">
                <div class="confidence-fill" style="width: ${data.ml_score}%"></div>
            </div>
        </div>
    `;
}

// Initial status check
async function checkStatus() {
    try {
        const resp = await fetch(API_BASE + "/health");
        if (!resp.ok) throw new Error();
        document.getElementById('connection-status').innerHTML = '<span style="font-size: 0.8rem; font-weight: 600; color: var(--success);">SYSTEM READY</span>';
    } catch {
        document.getElementById('connection-status').innerHTML = '<span style="font-size: 0.8rem; font-weight: 600; color: var(--danger);">BACKEND OFFLINE</span>';
    }
}

checkStatus();
setInterval(checkStatus, 5000);
