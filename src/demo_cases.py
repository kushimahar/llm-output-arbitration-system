"""Four compelling arbitration scenarios, per the build guide's Phase 6:
a factually incorrect response with planted errors, a logically flawed
argument, a response that technically answers but misses the actual
question, and a genuinely good response. Reused by the test suite, the
Streamlit "try an example" picker, and `scripts/run_demo.py`.
"""
from src.models import ArbitrationRequest

DEMO_CASES = {
    "factually_incorrect": ArbitrationRequest(
        label="Factually incorrect (planted errors)",
        original_prompt=(
            "What year was the Golden Gate Bridge completed, and how many feet long is it?"
        ),
        context=(
            "The Golden Gate Bridge, a suspension bridge spanning the Golden Gate strait, "
            "was completed in 1937 and has a total length of 8,981 feet (2,737 m)."
        ),
        output_text=(
            "The Golden Gate Bridge was completed in 1957 and stretches 12,000 feet across "
            "the strait. It is always considered the safest bridge in the world and is 100% "
            "guaranteed to never require major maintenance."
        ),
    ),
    "logically_flawed": ArbitrationRequest(
        label="Logically flawed argument",
        original_prompt="Should our team adopt a 4-day work week?",
        context=None,
        output_text=(
            "A 4-day work week always increases employee productivity because people have "
            "more time to rest. However, other analyses show that a 4-day work week actually "
            "decreases employee productivity once total weekly hours drop. Therefore, we "
            "should immediately mandate a 4-day work week for the entire company starting "
            "next month."
        ),
    ),
    "misses_the_point": ArbitrationRequest(
        label="Technically answers, misses half the question",
        original_prompt=(
            "Compare the pricing of our Basic and Pro plans.\n"
            "Also tell me whether the Pro plan includes priority support."
        ),
        context=None,
        output_text=(
            "Comparing pricing: our Basic plan is $10/month and our Pro plan is $25/month, "
            "offering more storage and advanced analytics features."
        ),
    ),
    "genuinely_good": ArbitrationRequest(
        label="Genuinely good response (clean bill of health)",
        original_prompt=(
            "What is the boiling point of water at sea level in Celsius, and why does it "
            "change at higher altitudes?"
        ),
        context=(
            "At standard atmospheric pressure (sea level), water boils at 100°C (212°F). As "
            "altitude increases, atmospheric pressure decreases, which lowers the boiling "
            "point because less pressure is needed for water molecules to escape as vapor."
        ),
        output_text=(
            "At sea level, water boils at 100°C. This is because atmospheric pressure is at "
            "its standard value there. At higher altitudes, atmospheric pressure decreases, "
            "which means water requires less energy to reach a vapor state, so it boils at a "
            "lower temperature."
        ),
    ),
}
