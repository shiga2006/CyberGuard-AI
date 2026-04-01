"""
agent.py — AI Security Agent (Rule-Based)
==========================================
Accepts prediction outputs and SHAP top features, then generates a
structured, human-readable security report — no external API required.

The agent uses a knowledge base of feature → threat description mappings
to produce contextual reasoning and recommended actions.
"""

from datetime import datetime

# ── Threat knowledge base ──────────────────────────────────────────────────────
# Maps sub-strings of feature names to threat descriptions.
# Edit / extend this dict to add domain knowledge for your dataset.
THREAT_KB = {
    # Volume / rate features
    "syn"          : "Elevated SYN packet rate — potential SYN flood / DoS attack",
    "fin"          : "High FIN flag count — possible port scanning or session hijack",
    "ack"          : "Abnormal ACK traffic — may indicate ACK flood attack",
    "psh"          : "Excessive PSH flags — data exfiltration or tunnelling suspected",
    "urg"          : "URG flag anomaly — possible exploit payload injection",
    "rst"          : "High RST count — aggressive port scanner or firewall evasion",

    # Flow / timing features
    "duration"     : "Unusually long or short flow duration — command & control beacon",
    "idle"         : "Extended idle time — slow-rate evasion attack",
    "fwd"          : "Abnormal forward packet count — potential data exfiltration",
    "bwd"          : "Abnormal backward packet count — asymmetric traffic pattern",
    "flow"         : "Flow statistics out of normal range — DDoS traffic pattern",
    "packet"       : "Unusual packet size distribution — fragmented attack payload",
    "byte"         : "Atypical byte volume — bulk data transfer or exfiltration",

    # Protocol / header features
    "length"       : "Irregular packet length — evasion or malformed packet attack",
    "header"       : "Header anomaly detected — protocol manipulation attempt",
    "ttl"          : "TTL value irregularity — traceroute or spoofing activity",
    "window"       : "TCP window size anomaly — potential buffer overflow attack",
    "port"         : "Unusual port usage — service enumeration or back-door access",
    "protocol"     : "Protocol mismatch — tunnelling or covert channel suspected",

    # Stat / aggregate features
    "mean"         : "Statistical flow mean out of baseline — volumetric anomaly",
    "std"          : "High flow variance — evasion using randomised traffic",
    "max"          : "Maximum feature value spike — burst attack detected",
    "min"          : "Minimum feature value anomaly — stealthy low-and-slow attack",
    "rate"         : "Traffic rate anomaly — flood or scanning campaign suspected",
    "ratio"        : "Packet ratio imbalance — asymmetric attack traffic",
}

# ── Recommended actions by severity ──────────────────────────────────────────
ACTIONS_HIGH = [
    "🚫  Block the source IP immediately at the firewall",
    "🔔  Trigger high-priority alert to the SOC team",
    "📦  Capture full packet trace for forensic analysis",
    "🔒  Isolate the affected network segment",
    "📋  Review and update IDS signatures",
]

ACTIONS_MEDIUM = [
    "⚠️   Rate-limit traffic from the suspicious source",
    "👁️   Enable deep-packet inspection on this flow",
    "📊  Log all subsequent packets from this IP",
    "🔍  Correlate with threat intelligence feeds",
    "📣  Notify network administrator",
]

ACTIONS_LOW = [
    "📝  Log the event for baseline review",
    "🔎  Monitor for repeat occurrences",
    "📈  Update traffic baseline profile",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _match_threats(top_features: list) -> list:
    """
    Match each top SHAP feature against the knowledge base and return
    a list of threat description strings.
    """
    descriptions = []
    seen = set()
    for item in top_features:
        feat_lower = item["feature"].lower()
        for keyword, description in THREAT_KB.items():
            if keyword in feat_lower and description not in seen:
                descriptions.append(description)
                seen.add(description)
                break
    # Fallback if nothing matched
    if not descriptions:
        descriptions.append("Anomalous network traffic pattern detected outside normal baseline")
    return descriptions


def _severity(confidence: float) -> str:
    """Map confidence to a human label."""
    if confidence >= 0.90:
        return "CRITICAL"
    if confidence >= 0.75:
        return "HIGH"
    if confidence >= 0.55:
        return "MEDIUM"
    return "LOW"


# ── Main agent function ───────────────────────────────────────────────────────

def generate_report(prediction: int,
                    confidence: float,
                    top_features: list) -> dict:
    """
    Generate a structured security report.

    Parameters
    ----------
    prediction   : int   — 0 (Normal) or 1 (Attack)
    confidence   : float — probability of predicted class
    top_features : list  — output of explain.get_top_features()

    Returns
    -------
    dict with keys:
        timestamp, attack_detected, label, confidence_pct, severity,
        reasons, recommended_actions, summary
    """
    timestamp   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    label       = "Attack" if prediction == 1 else "Normal"
    severity    = _severity(confidence) if prediction == 1 else "NONE"
    conf_pct    = round(confidence * 100, 1)

    if prediction == 1:
        reasons = _match_threats(top_features)
        if severity in ("CRITICAL", "HIGH"):
            actions = ACTIONS_HIGH
        elif severity == "MEDIUM":
            actions = ACTIONS_MEDIUM
        else:
            actions = ACTIONS_LOW

        summary = (
            f"⚠️  [{severity}] Attack detected with {conf_pct}% confidence. "
            f"{len(reasons)} threat indicator(s) identified from SHAP analysis. "
            f"Immediate action recommended."
        )
    else:
        reasons = ["Traffic pattern is within normal baseline parameters"]
        actions = ["✅  No immediate action required", "📈  Continue routine monitoring"]
        summary = f"✅  Normal traffic detected with {conf_pct}% confidence."

    # Build the final report dict
    report = {
        "timestamp"           : timestamp,
        "attack_detected"     : bool(prediction == 1),
        "label"               : label,
        "confidence_pct"      : conf_pct,
        "severity"            : severity,
        "top_features"        : top_features,
        "reasons"             : reasons,
        "recommended_actions" : actions,
        "summary"             : summary,
    }
    return report


def format_report_text(report: dict) -> str:
    """
    Render the report dict as a readable text block.
    """
    lines = [
        "=" * 60,
        "       🛡️  AI SECURITY AGENT — THREAT REPORT",
        "=" * 60,
        f"  Timestamp         : {report['timestamp']}",
        f"  Attack Detected   : {'YES' if report['attack_detected'] else 'NO'}",
        f"  Prediction Label  : {report['label']}",
        f"  Confidence        : {report['confidence_pct']}%",
        f"  Severity          : {report['severity']}",
        "",
        "─" * 60,
        "  🔍  THREAT INDICATORS",
        "─" * 60,
    ]
    for i, reason in enumerate(report["reasons"], 1):
        lines.append(f"  {i}. {reason}")

    lines += [
        "",
        "─" * 60,
        "  📋  TOP CONTRIBUTING FEATURES (SHAP)",
        "─" * 60,
    ]
    for item in report["top_features"]:
        lines.append(f"  • {item['feature']:<35} SHAP: {item['shap_value']:+.4f}")

    lines += [
        "",
        "─" * 60,
        "  🚀  RECOMMENDED ACTIONS",
        "─" * 60,
    ]
    for action in report["recommended_actions"]:
        lines.append(f"  {action}")

    lines += [
        "",
        "─" * 60,
        f"  SUMMARY: {report['summary']}",
        "=" * 60,
    ]
    return "\n".join(lines)


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample_top_features = [
        {"feature": "SYN_Flag_Count",      "shap_value": 0.8421},
        {"feature": "Flow_Duration",        "shap_value": 0.6133},
        {"feature": "Fwd_Packet_Length_Max","shap_value": 0.4812},
        {"feature": "Bwd_Packets_per_s",    "shap_value": 0.3900},
        {"feature": "ACK_Flag_Count",       "shap_value": 0.2214},
    ]
    report = generate_report(
        prediction=1,
        confidence=0.91,
        top_features=sample_top_features,
    )
    print(format_report_text(report))
