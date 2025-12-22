import streamlit as st
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Any, Optional
import re

st.set_page_config(page_title="Old Bailey Proceedings Viewer", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for academic styling
st.markdown("""
<style>
    .narrative-text {
        line-height: 1.8;
        text-align: justify;
    }
    .section-header {
        border-bottom: 2px solid #333;
        padding-bottom: 5px;
        margin-top: 20px;
        margin-bottom: 15px;
    }
    .metadata-table {
        width: 100%;
        margin: 10px 0;
    }
    .metadata-table td {
        padding: 5px;
        border-bottom: 1px solid #ddd;
    }
    .metadata-table td:first-child {
        font-weight: bold;
        width: 150px;
    }
</style>
""", unsafe_allow_html=True)

def parse_xml_file(file_path: str) -> ET.Element:
    """Parse the XML file and return the root element."""
    encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']

    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                content = f.read()
            tree = ET.fromstring(content)
            return tree
        except (UnicodeDecodeError, ET.ParseError):
            continue

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        tree = ET.fromstring(content)
        return tree
    except Exception as e:
        raise ValueError(f"Could not parse XML file: {str(e)}")

def clean_text(text: str) -> str:
    """Clean and normalize text content."""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def get_element_text(element: ET.Element) -> str:
    """Extract all text from an element and its children."""
    return clean_text(''.join(element.itertext()))

def extract_person_info(person_elem: ET.Element) -> Dict[str, Any]:
    """Extract detailed person information."""
    info = {
        'id': person_elem.get('id', ''),
        'type': person_elem.get('type', ''),
        'name': get_element_text(person_elem)
    }

    # Extract all interpretation elements
    for interp in person_elem.findall('.//interp'):
        key = interp.get('type', '')
        value = interp.get('value', '')
        if key:
            info[key] = value

    return info

def extract_rs_info(rs_elem: ET.Element) -> Dict[str, Any]:
    """Extract information from rs (referencing string) elements."""
    info = {
        'id': rs_elem.get('id', ''),
        'type': rs_elem.get('type', ''),
        'text': get_element_text(rs_elem)
    }

    # Extract categories from interp elements
    for interp in rs_elem.findall('.//interp'):
        key = interp.get('type', '')
        value = interp.get('value', '')
        if key:
            info[key] = value

    return info

def extract_narrative_paragraphs(trial_elem: ET.Element) -> List[str]:
    """Extract narrative paragraphs preserving the trial flow."""
    paragraphs = []
    for p in trial_elem.findall('.//p'):
        text = get_element_text(p)
        if text and len(text) > 20:
            paragraphs.append(text)
    return paragraphs

def parse_session_metadata(root: ET.Element) -> Dict[str, Any]:
    """Extract session-level metadata."""
    session = {}

    # Get session div0
    div0 = root.find('.//div0[@type="sessionsPaper"]')
    if div0 is not None:
        session['id'] = div0.get('id', '')

        # Extract date and URI from interp elements
        for interp in div0.findall('./interp'):
            interp_type = interp.get('type', '')
            value = interp.get('value', '')
            if interp_type:
                session[interp_type] = value

    return session

def parse_front_matter(root: ET.Element) -> Optional[Dict[str, Any]]:
    """Parse front matter section."""
    front_matter = root.find('.//div1[@type="frontMatter"]')
    if front_matter is None:
        return None

    fm = {
        'id': front_matter.get('id', ''),
        'paragraphs': []
    }

    for p in front_matter.findall('.//p'):
        text = get_element_text(p)
        if text:
            fm['paragraphs'].append(text)

    return fm

def parse_trial_account(trial_elem: ET.Element) -> Dict[str, Any]:
    """Parse a complete trial account with all entities and relationships."""
    trial = {
        'id': trial_elem.get('id', ''),
        'defendants': [],
        'victims': [],
        'prosecutors': [],
        'offences': [],
        'verdicts': [],
        'punishments': [],
        'narrative': []
    }

    # Extract all defendants
    for person in trial_elem.findall('.//persName[@type="defendantName"]'):
        trial['defendants'].append(extract_person_info(person))

    # Extract victims
    for person in trial_elem.findall('.//persName[@type="victimName"]'):
        trial['victims'].append(extract_person_info(person))

    # Extract prosecutors
    for person in trial_elem.findall('.//persName[@type="prosecutorName"]'):
        trial['prosecutors'].append(extract_person_info(person))

    # Extract offence descriptions
    for rs in trial_elem.findall('.//rs[@type="offenceDescription"]'):
        trial['offences'].append(extract_rs_info(rs))

    # Extract verdicts
    for rs in trial_elem.findall('.//rs[@type="verdictDescription"]'):
        trial['verdicts'].append(extract_rs_info(rs))

    # Extract punishments
    for rs in trial_elem.findall('.//rs[@type="punishmentDescription"]'):
        trial['punishments'].append(extract_rs_info(rs))

    # Extract narrative flow
    trial['narrative'] = extract_narrative_paragraphs(trial_elem)

    return trial

def parse_all_trials(root: ET.Element) -> List[Dict[str, Any]]:
    """Parse all trial accounts in the session."""
    trials = []
    for trial_elem in root.findall('.//div1[@type="trialAccount"]'):
        trial = parse_trial_account(trial_elem)
        trials.append(trial)
    return trials

def display_person_table(people: List[Dict[str, Any]], title: str):
    """Display people information in a structured table format."""
    if not people:
        return

    st.markdown(f"**{title}:**")
    for person in people:
        details = []
        if person.get('name'):
            details.append(person['name'])
        if person.get('age'):
            details.append(f"Age: {person['age']}")
        if person.get('gender'):
            details.append(f"Gender: {person['gender']}")
        if person.get('occupation'):
            details.append(f"Occupation: {person['occupation']}")

        st.markdown(f"- {', '.join(details)}")

def display_trial(trial: Dict[str, Any], trial_num: int):
    """Display a trial in academic format with overview and narrative together."""
    st.markdown(f"## Trial {trial_num}: {trial['id']}")
    st.markdown("<hr>", unsafe_allow_html=True)

    # Overview Section
    st.markdown("### Overview")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### Parties")

        # Display defendants
        if trial['defendants']:
            display_person_table(trial['defendants'], "Defendants")

        # Display victims
        if trial['victims']:
            display_person_table(trial['victims'], "Victims")

        # Display prosecutors
        if trial['prosecutors']:
            display_person_table(trial['prosecutors'], "Prosecutors")

    with col2:
        st.markdown("#### Case Information")

        # Display offences
        if trial['offences']:
            st.markdown("**Offences:**")
            for i, offence in enumerate(trial['offences'], 1):
                category = offence.get('offenceCategory', 'Unknown')
                subcategory = offence.get('offenceSubcategory', '')
                if subcategory:
                    st.markdown(f"{i}. {category} ({subcategory})")
                else:
                    st.markdown(f"{i}. {category}")

        # Display verdicts
        if trial['verdicts']:
            st.markdown("**Verdicts:**")
            for i, verdict in enumerate(trial['verdicts'], 1):
                category = verdict.get('verdictCategory', 'Unknown')
                subcategory = verdict.get('verdictSubcategory', '')
                if subcategory:
                    st.markdown(f"{i}. {category} ({subcategory})")
                else:
                    st.markdown(f"{i}. {category}")

        # Display punishments
        if trial['punishments']:
            st.markdown("**Punishments:**")
            for i, punishment in enumerate(trial['punishments'], 1):
                category = punishment.get('punishmentCategory', 'Unknown')
                subcategory = punishment.get('punishmentSubcategory', '')
                if subcategory:
                    st.markdown(f"{i}. {category} ({subcategory})")
                else:
                    st.markdown(f"{i}. {category}")

    # Narrative Section
    st.markdown("### Trial Narrative")

    if trial['narrative']:
        for paragraph in trial['narrative']:
            st.markdown(f"<div class='narrative-text'>{paragraph}</div>", unsafe_allow_html=True)
            st.markdown("")
    else:
        st.markdown("*No narrative text available for this trial.*")

    # Structured data section
    with st.expander("View Structured Data"):
        if trial['offences']:
            st.markdown("**Offence Details:**")
            for i, offence in enumerate(trial['offences'], 1):
                st.json(offence)

        if trial['verdicts']:
            st.markdown("**Verdict Details:**")
            for i, verdict in enumerate(trial['verdicts'], 1):
                st.json(verdict)

        if trial['punishments']:
            st.markdown("**Punishment Details:**")
            for i, punishment in enumerate(trial['punishments'], 1):
                st.json(punishment)

def main():
    st.title("Old Bailey Proceedings Viewer")
    st.markdown("*Historical Trial Records from the Central Criminal Court*")
    st.markdown("<hr>", unsafe_allow_html=True)

    # File selection
    sample_dir = Path("sample")
    if not sample_dir.exists():
        st.error("Sample directory not found.")
        return

    xml_files = sorted(list(sample_dir.glob("*.xml")))

    if not xml_files:
        st.error("No XML files found in the sample directory.")
        return

    # Sidebar
    with st.sidebar:
        st.header("Session Selection")
        selected_file = st.selectbox(
            "Select court session:",
            options=xml_files,
            format_func=lambda x: x.stem
        )

        st.markdown("<hr>", unsafe_allow_html=True)

        # Load and display session info
        if selected_file:
            try:
                root = parse_xml_file(str(selected_file))
                session = parse_session_metadata(root)

                st.markdown("### Session Information")
                if session.get('date'):
                    date_str = session['date']
                    formatted_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
                    st.markdown(f"**Date:** {formatted_date}")
                if session.get('id'):
                    st.markdown(f"**Session ID:** {session['id']}")

            except Exception as e:
                st.error(f"Error loading session metadata: {e}")

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("### About")
        st.markdown("""
        This viewer displays Old Bailey trial records encoded in TEI XML format.

        **Structure:**
        - Each file represents one court session
        - `div1[trialAccount]` elements contain individual trials
        - Entities are linked via `<join>` tags
        """)

    # Main content
    if selected_file:
        try:
            with st.spinner(f"Loading session {selected_file.stem}..."):
                root = parse_xml_file(str(selected_file))
                session = parse_session_metadata(root)
                front_matter = parse_front_matter(root)
                trials = parse_all_trials(root)

            # Session overview
            st.markdown("## Session Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Trials", len(trials))

            total_defendants = sum(len(t['defendants']) for t in trials)
            col2.metric("Defendants", total_defendants)

            guilty_verdicts = sum(1 for t in trials for v in t['verdicts'] if v.get('verdictCategory') == 'guilty')
            col3.metric("Guilty Verdicts", guilty_verdicts)

            total_punishments = sum(len(t['punishments']) for t in trials)
            col4.metric("Sentences", total_punishments)

            st.markdown("<hr>", unsafe_allow_html=True)

            # Front matter section
            if front_matter:
                with st.expander("Session Front Matter"):
                    for para in front_matter['paragraphs']:
                        st.markdown(para)

            st.markdown("<hr>", unsafe_allow_html=True)

            # Trials section
            st.markdown("## Trial Accounts")

            if trials:
                # Trial navigation
                view_mode = st.radio(
                    "View mode:",
                    ["Display all trials", "Select individual trial"],
                    horizontal=True
                )

                st.markdown("<hr>", unsafe_allow_html=True)

                if view_mode == "Select individual trial":
                    trial_options = [f"Trial {i+1}: {t['id']}" for i, t in enumerate(trials)]
                    selected_idx = st.selectbox(
                        "Select trial:",
                        options=range(len(trials)),
                        format_func=lambda i: trial_options[i]
                    )

                    display_trial(trials[selected_idx], selected_idx + 1)

                else:
                    # Display all trials
                    for i, trial in enumerate(trials, 1):
                        display_trial(trial, i)
                        st.markdown("<hr style='margin: 40px 0;'>", unsafe_allow_html=True)

            else:
                st.warning("No trials found in this session.")

        except Exception as e:
            st.error(f"Error loading file: {str(e)}")
            with st.expander("Error details"):
                st.exception(e)

if __name__ == "__main__":
    main()
