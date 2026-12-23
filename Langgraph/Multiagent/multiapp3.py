import streamlit as st
from multiagent3 import plan_trip


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="AI Travel Planner",
    page_icon="✈️",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main-title {
    font-size: 48px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #888;
    font-size: 18px;
    margin-bottom: 30px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">✈️ AI Travel Planner</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Plan your trip with a multi-agent AI team</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("🧳 Trip Details")

    destination = st.text_input(
        "Destination",
        placeholder="Example: Dwarka"
    )

    days = st.number_input(
        "Number of days",
        min_value=1,
        max_value=30,
        value=5
    )

    budget = st.text_input(
        "Budget",
        placeholder="Example: ₹20,000"
    )

    preferences = st.text_area(
        "Travel preferences",
        placeholder="Example: temples, vegetarian food, low budget"
    )

    plan_button = st.button(
        "✈️ Plan My Trip",
        use_container_width=True
    )


# --------------------------------------------------
# INITIAL SCREEN
# --------------------------------------------------

if not plan_button:

    st.info(
        "Enter your trip details in the sidebar and click "
        "**Plan My Trip**."
    )


# --------------------------------------------------
# RUN TRAVEL PLANNER
# --------------------------------------------------

if plan_button:

    if not destination:

        st.warning(
            "Please enter a destination."
        )

    else:

        # ------------------------------------------
        # CREATE USER REQUEST
        # ------------------------------------------

        user_request = f"""
Plan a {days}-day trip to {destination}.

Budget:
{budget if budget else "Not specified"}

Travel preferences:
{preferences if preferences else "Not specified"}
"""


        # ------------------------------------------
        # RUN LANGGRAPH
        # ------------------------------------------

        try:

            with st.spinner(
                "Your AI travel team is planning your trip..."
            ):

                response = plan_trip(
                    user_request,
                    days
                )

        except Exception as e:

            st.error(
                f"Something went wrong:\n\n{e}"
            )

            st.stop()


        # ------------------------------------------
        # FINAL RESULT
        # ------------------------------------------

        st.divider()

        st.subheader("🗺️ Your Travel Plan")

        final_message = response["messages"][-1]

        st.markdown(
            final_message.content,
            unsafe_allow_html=True
        )