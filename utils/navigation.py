import streamlit as st


def page_navigation(
    previous_page=None,
    next_page=None,
    show_home=False,
    home_page="app.py",
):
    """Render Previous/Home/Next navigation controls when requested."""
    buttons = []

    if previous_page:
        buttons.append("previous")
    if show_home:
        buttons.append("home")
    if next_page:
        buttons.append("next")

    # Do not call st.columns(0). This is required by Streamlit.
    if not buttons:
        return

    st.divider()
    cols = st.columns(len(buttons))
    i = 0

    if previous_page:
        with cols[i]:
            if st.button("⬅ Previous", use_container_width=True):
                st.switch_page(previous_page)
        i += 1

    if show_home:
        with cols[i]:
            if st.button("🏠 Home", use_container_width=True):
                st.switch_page(home_page)
        i += 1

    if next_page:
        with cols[i]:
            if st.button("Next ➡", use_container_width=True):
                st.switch_page(next_page)
