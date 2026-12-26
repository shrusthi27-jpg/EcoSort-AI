
import streamlit as st
import urllib.parse

def show_recycling_finder():

    st.title("♻️ Nearby Recycling Centre Finder")

    st.write(
        "Find recycling centres near your city or area "
        "using Google Maps."
    )

    st.info(
        "Enter your location to search for recycling "
        "centres and waste collection facilities."
    )

    location = st.text_input(
        "Enter your city, area or PIN code",
        placeholder="Example: Pune, Maharashtra"
    )

    waste_type = st.selectbox(
        "Select waste type",
        [
            "All Recycling Centres",
            "Plastic Recycling",
            "Paper Recycling",
            "Glass Recycling",
            "Metal Recycling",
            "E-waste Recycling"
        ]
    )

    if st.button("Find Recycling Centres", use_container_width=True):

        if not location.strip():
            st.warning("Please enter your location.")
        else:

            if waste_type == "All Recycling Centres":
                search_query = f"recycling centres near {location}"
            else:
                search_query = (
                    f"{waste_type} centres near {location}"
                )

            encoded_query = urllib.parse.quote_plus(search_query)

            maps_url = (
                "https://www.google.com/maps/search/?api=1&query="
                + encoded_query
            )

            st.success("Your recycling centre search is ready!")

            st.markdown(
                f"[📍 Open Recycling Centres in Google Maps]({maps_url})"
            )

            st.caption(
                "Check the centre's accepted materials, opening hours "
                "and contact details before visiting."
            )
