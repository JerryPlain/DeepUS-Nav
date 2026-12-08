"""Static integration checks that do not require a GPU or a running ROS graph."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


def _parameters(node: str) -> dict:
    config = yaml.safe_load((ROOT / "config/deepusnav_console.yaml").read_text())
    return config[node]["ros__parameters"]


def test_atlas_topic_is_shared_and_recorded() -> None:
    console = _parameters("deepusnav_console")
    inference = _parameters("deepusnav_inference")
    topic = "/deepusnav/atlas/localisation"
    assert console["atlas_result_topic"] == topic
    assert inference["atlas_result_topic"] == topic
    assert topic in console["record_topics"]


def test_atlas_artifact_contract_is_configured() -> None:
    inference = _parameters("deepusnav_inference")
    # The yaml key is the `custom` profile's manual override and nothing else: every
    # other profile decides for itself, so asserting it is True here was asserting
    # against the yaml's own comment, and had been failing since profiles took the
    # decision over. What has to hold is that the atlas profiles turn the atlas on.
    from rus_wm.model_profiles import resolve_model_profile
    assert inference["atlas_enabled"] is False
    for profile in ("atlas", "dino_atlas", "vjepa_atlas"):
        assert resolve_model_profile(profile, "/unused").atlas_enabled is True
    assert resolve_model_profile("dino", "/unused").atlas_enabled is False
    assert inference["atlas_k"] == 8
    assert inference["atlas_target_tolerance_mm"] > 0
    assert inference["atlas_index_path"].endswith("__metric.pt")
    assert inference["atlas_target_path"].endswith("target_spine_cpr.json")


def test_ui_contains_complete_atlas_panel() -> None:
    tree = ET.parse(ROOT / "ui/deepusnav.ui")
    names = {element.attrib["name"] for element in tree.iter() if "name" in element.attrib}
    assert {
        "atlas_group",
        "atlas_status",
        "atlas_coordinate",
        "atlas_offset",
        "atlas_goal",
        "atlas_belief",
        "atlas_plan",
        "atlas_model",
        "atlas_contract",
    } <= names


def test_generated_ui_class_matches_the_ui_file() -> None:
    """The console imports the pyside6-uic output, not the .ui XML.  Editing the XML and
    forgetting to regenerate crashed every refresh tick with AttributeError on the new
    widget while the XML-only test above stayed green -- so check the class itself."""
    import xml.etree.ElementTree as ET

    pytest.importorskip("PySide6", reason="the console's Qt binding is not installed here")
    from ui.Ui_deepusnav import Ui_DeepUSNavConsole

    tree = ET.parse(ROOT / "ui/deepusnav.ui")
    # uic emits the top-level window as `<Name>.setObjectName(...)`, every child as
    # `self.<name> = ...`; only the children are attributes of the generated class.
    top = tree.getroot().find("widget").attrib["name"]
    widgets = {e.attrib["name"] for e in tree.iter("widget")
               if "name" in e.attrib and e.attrib["name"] != top}
    source = (ROOT / "ui/Ui_deepusnav.py").read_text()
    missing = sorted(w for w in widgets if f"self.{w} = " not in source)
    assert not missing, f"regenerate with pyside6-uic; Ui_deepusnav.py lacks {missing}"
    assert "atlas_plan" in widgets
    assert Ui_DeepUSNavConsole is not None


# --------------------------------------------------- the panel follows the route ----
class _Label:
    """Enough of a QLabel to record what the panel would have shown."""

    def __init__(self, text: str = "") -> None:
        self.text_, self.style, self.title_ = text, "", ""

    def setText(self, text: str) -> None:
        self.text_ = text

    def setStyleSheet(self, style: str) -> None:
        self.style = style

    def setTitle(self, title: str) -> None:
        self.title_ = title

    def title(self) -> str:
        return self.title_


def _panel():
    """A console stand-in: the atlas panel's widgets and the one parameter it reads."""
    from types import SimpleNamespace
    names = ("atlas_group", "atlas_status", "atlas_coordinate", "atlas_offset",
             "atlas_goal", "atlas_belief", "atlas_plan", "atlas_model", "atlas_contract")
    pytest.importorskip("cv2", reason="the console's dependencies are not installed here")
    pytest.importorskip("rclpy", reason="no ROS 2 on this machine")
    from rus_wm.deepusnav_console import DeepUSNavConsole
    ui = SimpleNamespace(**{n: _Label() for n in names})
    panel = SimpleNamespace(ui=ui, ros=SimpleNamespace(params={"image_timeout_sec": 1.0}))
    # The proposed-move row is the one part both routes share; it is bound so the panel
    # is exercised as a whole rather than up to its last line.
    panel._refresh_plan = lambda plan: DeepUSNavConsole._refresh_plan(panel, plan)
    panel._ATLAS_TITLE = DeepUSNavConsole._ATLAS_TITLE
    panel._ATLAS_CONTRACT = DeepUSNavConsole._ATLAS_CONTRACT
    return panel


def _wm_result(**over) -> dict:
    plan = {"action": [0.87, 0.63, -0.99], "displacement_mm": [2.6, 1.9, 0.0],
            "step_mm": 3.2, "d_alpha_rad": -0.1, "cost_now": 164.632,
            "cost_after": 115.537, "cost_unit": "latent",
            "planner": {"planner": "greedy", "n_candidates": 8, "include_no_op": True,
                        "seed": 0},
            "goal": {"kind": "appearance goal set", "exemplars": 1998, "k": 5},
            "surface_motion": {}, "latency_ms": 938.0}
    plan.update(over.pop("plan", {}))
    return {"status": "ok", "route": "world_model", "encoder": "vjepa2_vitl",
            "checkpoint": "vjepa2_dino_wm_main.pt", "feature_dim": 1024,
            "latency_ms": 938.0, "plan": plan, **over}


def test_the_world_model_route_never_shows_the_atlass_empty_rows() -> None:
    """The atlas panel's quantities do not exist on this route. Printed as nan they read
    as a broken measurement instead of an absent one."""
    pytest.importorskip("cv2", reason="the console's dependencies are not installed here")
    pytest.importorskip("rclpy", reason="no ROS 2 on this machine")
    from rus_wm.deepusnav_console import DeepUSNavConsole
    panel = _panel()
    DeepUSNavConsole._refresh_world_model(panel, _wm_result(), age=0.16)
    shown = " ".join(w.text_ for w in vars(panel.ui).values())
    assert "nan" not in shown and "u-hat" not in shown and "offset to L4" not in shown
    assert "DINO-WM over vjepa2_vitl" in panel.ui.atlas_group.title()
    assert "vjepa2_dino_wm_main.pt" in panel.ui.atlas_model.text_
    assert "1,998 L4 views" in panel.ui.atlas_coordinate.text_
    assert "164.632 -> 115.537" in panel.ui.atlas_goal.text_ and "latent" in panel.ui.atlas_goal.text_
    # The one thing the operator must not conclude from this panel.
    assert "no position estimate" in panel.ui.atlas_contract.text_
    assert "no retrieval belief" in panel.ui.atlas_belief.text_


def test_the_oracle_goal_is_marked_in_the_panel_not_just_the_json() -> None:
    pytest.importorskip("cv2", reason="the console's dependencies are not installed here")
    pytest.importorskip("rclpy", reason="no ROS 2 on this machine")
    from rus_wm.deepusnav_console import DeepUSNavConsole
    panel = _panel()
    DeepUSNavConsole._refresh_world_model(
        panel, _wm_result(plan={"goal": {"kind": "single goal picture (oracle protocol)",
                                         "latent": [256, 1024]}}), age=0.2)
    assert "oracle" in panel.ui.atlas_coordinate.text_


def test_the_cem_planner_shows_its_budget_and_what_is_still_queued() -> None:
    pytest.importorskip("cv2", reason="the console's dependencies are not installed here")
    pytest.importorskip("rclpy", reason="no ROS 2 on this machine")
    from rus_wm.deepusnav_console import DeepUSNavConsole
    panel = _panel()
    DeepUSNavConsole._refresh_world_model(panel, _wm_result(plan={
        "planner": {"planner": "cem", "num_samples": 300, "horizon": 5, "opt_steps": 10,
                    "topk": 30}, "queued": 3}), age=0.2)
    assert "300 samples x 5 steps x 10 rounds" in panel.ui.atlas_offset.text_
    assert "3 action(s) still queued" in panel.ui.atlas_offset.text_


def test_switching_back_to_the_atlas_restores_its_headings() -> None:
    pytest.importorskip("cv2", reason="the console's dependencies are not installed here")
    pytest.importorskip("rclpy", reason="no ROS 2 on this machine")
    from rus_wm.deepusnav_console import DeepUSNavConsole
    panel = _panel()
    DeepUSNavConsole._refresh_world_model(panel, _wm_result(), age=0.16)
    DeepUSNavConsole._atlas_panel_titles(panel)
    assert "Population Atlas" in panel.ui.atlas_group.title()
    assert "anatomical estimates" in panel.ui.atlas_contract.text_
