def predict_fault(symptoms):

    text = symptoms.lower()

    if "pressure" in text:
        return {
            "fault": "Hydraulic Pressure Instability",
            "confidence": 78,
            "solution": "Check pressure relief valve, inspect pump output and verify hydraulic fluid level."
        }

    elif "noise" in text:
        return {
            "fault": "Pump Cavitation",
            "confidence": 85,
            "solution": "Check inlet suction line, remove air bubbles and ensure proper fluid level."
        }

    elif "overheating" in text:
        return {
            "fault": "Hydraulic System Overheating",
            "confidence": 82,
            "solution": "Inspect cooling system, check oil viscosity and ensure proper ventilation."
        }

    else:
        return {
            "fault": "Unknown Hydraulic Fault",
            "confidence": 60,
            "solution": "Further inspection required. Check pump, valves and hydraulic lines."
        }