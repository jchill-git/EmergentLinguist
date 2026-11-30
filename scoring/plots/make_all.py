"""
Draw every figure (1000-word story), after checking that the scores match summary.csv.

    .venv.nosync/bin/python scoring/plots/make_all.py
"""

import common
import fig1_model_size
import fig2_thinking
import fig3_story_size
import fig4_directions

if __name__ == "__main__":
    common.check_against_summary()
    print("scores match summary.csv")
    for which in ("total", "active"):
        fig1_model_size.draw("1000", which)
    fig2_thinking.draw("1000")
    fig3_story_size.draw()
    fig4_directions.draw("1000")
