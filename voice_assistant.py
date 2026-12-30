import json

import streamlit as st


def render_voice_assistant(category, probability, factors):
    """Render browser speech controls; audio is generated locally by the browser."""
    spoken_factors = "; ".join(factors) if factors else "No explanation factors are available."
    speech_text = (
        f"The model output is {category} risk, with a model probability of "
        f"{probability:.1%}. Important model explanation factors: {spoken_factors}. "
        "This is an academic model output, not a medical diagnosis or a measure "
        "of your actual cardiovascular risk. Please consult a qualified health "
        "professional for medical advice."
    )
    safe_text = json.dumps(speech_text).replace("<", "\\u003c")
    html = f"""
        <div style="font-family:Arial,sans-serif;background:#f4f1ff;color:#393354;
                    border:1px solid #ded9f1;border-radius:12px;padding:12px">
          <strong style="color:#7059c9">Voice explanation</strong>
          <div style="display:flex;gap:8px;margin-top:10px">
            <button id="play">Play</button>
            <button id="stop">Stop</button>
            <button id="replay">Replay</button>
          </div>
          <small id="status" role="status" style="display:block;margin-top:8px"></small>
        </div>
        <script>
          const text = {safe_text};
          const status = document.getElementById("status");
          const playButton = document.getElementById("play");
          const stopButton = document.getElementById("stop");
          const replayButton = document.getElementById("replay");
          const supported = "speechSynthesis" in window &&
                            "SpeechSynthesisUtterance" in window;
          if (!supported) {{
            status.textContent = "Speech playback is unavailable in this browser.";
            playButton.disabled = stopButton.disabled = replayButton.disabled = true;
          }} else {{
            function speak() {{
              window.speechSynthesis.cancel();
              const utterance = new SpeechSynthesisUtterance(text);
              utterance.onend = () => status.textContent = "Playback finished.";
              utterance.onerror = () => status.textContent = "Browser speech playback failed.";
              status.textContent = "Speaking…";
              window.speechSynthesis.speak(utterance);
            }}
            playButton.onclick = speak;
            replayButton.onclick = speak;
            stopButton.onclick = () => {{
              window.speechSynthesis.cancel();
              status.textContent = "Playback stopped.";
            }};
          }}
          for (const button of [playButton, stopButton, replayButton]) {{
            button.style.cssText = "background:#fff;color:#51418c;border:1px solid #ded9f1;"
                                 + "border-radius:7px;padding:7px 14px;cursor:pointer";
          }}
        </script>
        """
    if hasattr(st, "iframe"):
        st.iframe(html, height=128)
    else:
        st.components.v1.html(html, height=128, scrolling=False)
    with st.expander("Read-along transcript"):
        st.write(speech_text)
