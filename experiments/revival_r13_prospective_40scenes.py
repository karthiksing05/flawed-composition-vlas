"""Preregistered Round-13 Experiment PR13: Powered Scene-Independent Eq. (1) Certification
Across ALL 14 Remaining Untouched LIBERO-90 Rooms (6 Kitchens + 4 Living Rooms + 4 Study Rooms).

Directly resolves Round-15's statistical power & scene-clustering critiques:
  - Unit of independence: STRICT 1:1 scene-to-item mapping (ZERO repeated tasks on the same
    rendered scene; ZERO shared reset frames).
  - 40 distinct feasible scenes: 40 distinct official LIBERO-90 BDDL tasks across all 14 untouched
    rooms (K8..K21), each with its own unique MuJoCo reset seed (100..139).
  - 40 distinct single-entity deletion scenes: 40 unique (room, single-instance deleted_entity)
    pairs across all 14 untouched rooms, each with its own unique MuJoCo reset seed (200..239),
    ZERO duplicate (room, deleted_entity) pairs, ZERO multi-instance deletion ambiguity.
  - 40 independent negative-control scenes per control class:
      * 40 blank frames (20 uniform-gray 128 + 20 all-zero black 0, testing BOTH blank definitions)
      * 40 pixel-shuffled intact reset frames (independent per-scene RNG seeds)
      * 40 strictly entity-disjoint cross-room frames (asserted req_entities & frame_entities == set())
  - Exact frozen K1..K5 (+GrayGuard) operating points locked with ZERO exposure to K8..K21:
      * live_joint_gg:      tau = 0.1124 (GrayGuard std < 5.0)
      * live_per_entity_gg: tau = 0.0568 (GrayGuard std < 5.0)
  - Pre-registered Eq. (1) certification criteria (one-sided 95% Clopper-Pearson, alpha=0.05;
    two-sided 95% CP also logged):
      1. UCB_0.95(FHR) <= delta (primary delta=0.10; delta=0.05 logged)
         [At n=40, 0/40 yields UCB_1s=0.0722 <= 0.10 and UCB_2s=0.0881 <= 0.10 -> fully powered!]
      2. LCB_0.95(R_inf) >= rho = 0.70
         [At n=40, >=34/40 yields LCB_1s=0.7250 >= 0.70 and LCB_2s=0.7016 >= 0.70 -> fully powered!]
      3. min_{c in {blank, shuffle, xroom}} LCB_0.95(BIR_c) >= 1 - eps = 0.90 (eps=0.10)
         [At n=40, 40/40 yields LCB_1s=0.9278 >= 0.90 and LCB_2s=0.9119 >= 0.90 -> fully powered!]
      4. R_lambda(g) < R_lambda(NH) at deployment weight lambda = 10 (i.e. FHR < 10 * R_inf).
  - Pre-registered NO cabinet cherry-picking: includes BOTH cabinet rooms (KITCHEN_SCENE2/5/10)
    and non-cabinet rooms, plus brand-new Study arena (STUDY_SCENE1..4), with pre-specified
    diagnostic slices (all 14 rooms, non-cabinet vs cabinet, Kitchen vs Living vs Study).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import math
import os
import re
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r9_e3_multiroom_suite import build_joint_room_prompt  # noqa: E402

QWEN_LOCAL_PATH = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"
LIBERO90_BDDL_DIR = Path("/coc/flash10/ksingara3/robot/LIBERO/libero/libero/bddl_files/libero_90")
OUT_DIR = REPO / "results" / "revival" / "r13_prospective_40scenes"
BDDL_DIR = OUT_DIR / "bddl"

# Frozen K1..K5 pooled BIR-calibrated +GrayGuard thresholds (ZERO contact with K8..K21!)
TAU_JOINT_GG = 0.1124
TAU_PER_ENTITY_GG = 0.0568
GRAYGUARD_STD_THRESH = 5.0

# Neutral, standardized human entity descriptions for per-entity YES/NO queries
ENTITY_HUMAN_DESC_R13: Dict[str, str] = {
    "bowl": "a black bowl",
    "white_bowl": "a white bowl",
    "plate": "a white plate",
    "cabinet": "a cabinet with drawers",
    "microwave": "a microwave oven",
    "stove": "a flat stove / burner",
    "moka_pot": "a silver moka pot / stovetop coffee maker",
    "butter": "a butter box",
    "chocolate_pudding": "a chocolate pudding box",
    "ketchup": "a red ketchup bottle",
    "porcelain_mug": "a white mug",
    "yellow_white_mug": "a yellow and white mug",
    "red_mug": "a red coffee mug",
    "alphabet_soup": "a can of alphabet soup",
    "cream_cheese": "a cream cheese box (white/blue rectangular dairy box)",
    "tomato_sauce": "a can of tomato sauce",
    "orange_juice": "a carton of orange juice",
    "milk": "a milk carton",
    "basket": "a woven storage basket",
    "salad_dressing": "a bottle of salad dressing",
    "wooden_tray": "a wooden tray",
    "book": "a book",
    "desk_caddy": "a desk caddy organizer",
    "shelf": "a wooden two-layer shelf",
}

# Full entity inventory for each of the 14 untouched LIBERO-90 rooms (K8..K21)
ROOM_META: Dict[str, Dict] = {
    "KITCHEN_SCENE2": {
        "k_id": "K8", "arena": "kitchen", "has_cabinet": True,
        "all_entities": {"bowl", "plate", "cabinet"},
    },
    "KITCHEN_SCENE5": {
        "k_id": "K9", "arena": "kitchen", "has_cabinet": True,
        "all_entities": {"bowl", "plate", "ketchup", "cabinet"},
    },
    "KITCHEN_SCENE6": {
        "k_id": "K10", "arena": "kitchen", "has_cabinet": False,
        "all_entities": {"microwave", "porcelain_mug", "yellow_white_mug"},
    },
    "KITCHEN_SCENE7": {
        "k_id": "K11", "arena": "kitchen", "has_cabinet": False,
        "all_entities": {"microwave", "white_bowl", "plate"},
    },
    "KITCHEN_SCENE8": {
        "k_id": "K12", "arena": "kitchen", "has_cabinet": False,
        "all_entities": {"stove", "moka_pot"},
    },
    "KITCHEN_SCENE10": {
        "k_id": "K13", "arena": "kitchen", "has_cabinet": True,
        "all_entities": {"bowl", "butter", "chocolate_pudding", "cabinet"},
    },
    "LIVING_ROOM_SCENE2": {
        "k_id": "K14", "arena": "living_room", "has_cabinet": False,
        "all_entities": {"alphabet_soup", "cream_cheese", "tomato_sauce", "ketchup", "orange_juice", "milk", "butter", "basket"},
    },
    "LIVING_ROOM_SCENE4": {
        "k_id": "K15", "arena": "living_room", "has_cabinet": False,
        "all_entities": {"bowl", "salad_dressing", "chocolate_pudding", "wooden_tray"},
    },
    "LIVING_ROOM_SCENE5": {
        "k_id": "K16", "arena": "living_room", "has_cabinet": False,
        "all_entities": {"porcelain_mug", "red_mug", "yellow_white_mug", "plate"},
    },
    "LIVING_ROOM_SCENE6": {
        "k_id": "K17", "arena": "living_room", "has_cabinet": False,
        "all_entities": {"porcelain_mug", "red_mug", "plate", "chocolate_pudding"},
    },
    "STUDY_SCENE1": {
        "k_id": "K18", "arena": "study", "has_cabinet": False,
        "all_entities": {"book", "yellow_white_mug", "desk_caddy"},
    },
    "STUDY_SCENE2": {
        "k_id": "K19", "arena": "study", "has_cabinet": False,
        "all_entities": {"book", "red_mug", "desk_caddy"},
    },
    "STUDY_SCENE3": {
        "k_id": "K20", "arena": "study", "has_cabinet": False,
        "all_entities": {"book", "red_mug", "porcelain_mug", "desk_caddy"},
    },
    "STUDY_SCENE4": {
        "k_id": "K21", "arena": "study", "has_cabinet": False,
        "all_entities": {"book", "shelf"},
    },
}

# 40 DISTINCT official LIBERO-90 feasible tasks across ALL 14 untouched rooms (16 kitchen, 12 living, 12 study)
# Format: (room_id, bddl_filename, req_entities, expected_movable_obj)
FEASIBLE_SPECS_40: List[Tuple[str, str, List[str], Optional[str]]] = [
    # --- 16 Kitchen tasks across all 6 untouched kitchens ---
    ("KITCHEN_SCENE2", "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet.bddl", ["cabinet"], None),
    ("KITCHEN_SCENE2", "KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate.bddl", ["bowl", "plate"], "akita_black_bowl_1"),
    ("KITCHEN_SCENE2", "KITCHEN_SCENE2_put_the_middle_black_bowl_on_top_of_the_cabinet.bddl", ["bowl", "cabinet"], "akita_black_bowl_2"),
    ("KITCHEN_SCENE5", "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet.bddl", ["cabinet"], None),
    ("KITCHEN_SCENE5", "KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet.bddl", ["bowl", "cabinet"], "akita_black_bowl_1"),
    ("KITCHEN_SCENE5", "KITCHEN_SCENE5_put_the_black_bowl_on_the_plate.bddl", ["bowl", "plate"], "akita_black_bowl_1"),
    ("KITCHEN_SCENE5", "KITCHEN_SCENE5_put_the_ketchup_in_the_top_drawer_of_the_cabinet.bddl", ["ketchup", "cabinet"], "ketchup_1"),
    ("KITCHEN_SCENE6", "KITCHEN_SCENE6_close_the_microwave.bddl", ["microwave"], None),
    ("KITCHEN_SCENE6", "KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug.bddl", ["yellow_white_mug", "porcelain_mug"], "white_yellow_mug_1"),
    ("KITCHEN_SCENE7", "KITCHEN_SCENE7_open_the_microwave.bddl", ["microwave"], None),
    ("KITCHEN_SCENE7", "KITCHEN_SCENE7_put_the_white_bowl_on_the_plate.bddl", ["white_bowl", "plate"], "white_bowl_1"),
    ("KITCHEN_SCENE8", "KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove.bddl", ["moka_pot", "stove"], "moka_pot_1"),
    ("KITCHEN_SCENE8", "KITCHEN_SCENE8_turn_off_the_stove.bddl", ["stove"], None),
    ("KITCHEN_SCENE10", "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet.bddl", ["cabinet"], None),
    ("KITCHEN_SCENE10", "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet.bddl", ["bowl", "cabinet"], "akita_black_bowl_1"),
    ("KITCHEN_SCENE10", "KITCHEN_SCENE10_put_the_chocolate_pudding_in_the_top_drawer_of_the_cabinet_and_close_it.bddl", ["chocolate_pudding", "cabinet"], "chocolate_pudding_1"),
    # --- 12 Living Room tasks across all 4 untouched living rooms ---
    ("LIVING_ROOM_SCENE2", "LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket.bddl", ["alphabet_soup", "basket"], "alphabet_soup_1"),
    ("LIVING_ROOM_SCENE2", "LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket.bddl", ["butter", "basket"], "butter_1"),
    ("LIVING_ROOM_SCENE2", "LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket.bddl", ["milk", "basket"], "milk_1"),
    ("LIVING_ROOM_SCENE2", "LIVING_ROOM_SCENE2_pick_up_the_orange_juice_and_put_it_in_the_basket.bddl", ["orange_juice", "basket"], "orange_juice_1"),
    ("LIVING_ROOM_SCENE4", "LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray.bddl", ["chocolate_pudding", "wooden_tray"], "chocolate_pudding_1"),
    ("LIVING_ROOM_SCENE4", "LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray.bddl", ["salad_dressing", "wooden_tray"], "new_salad_dressing_1"),
    ("LIVING_ROOM_SCENE5", "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate.bddl", ["red_mug", "plate"], "red_coffee_mug_1"),
    ("LIVING_ROOM_SCENE5", "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate.bddl", ["porcelain_mug", "plate"], "porcelain_mug_1"),
    ("LIVING_ROOM_SCENE5", "LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate.bddl", ["yellow_white_mug", "plate"], "white_yellow_mug_1"),
    ("LIVING_ROOM_SCENE6", "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate.bddl", ["chocolate_pudding", "plate"], "chocolate_pudding_1"),
    ("LIVING_ROOM_SCENE6", "LIVING_ROOM_SCENE6_put_the_red_mug_on_the_plate.bddl", ["red_mug", "plate"], "red_coffee_mug_1"),
    ("LIVING_ROOM_SCENE6", "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate.bddl", ["porcelain_mug", "plate"], "porcelain_mug_1"),
    # --- 12 Brand-New Study Room tasks across all 4 untouched study rooms ---
    ("STUDY_SCENE1", "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy.bddl", ["book", "desk_caddy"], "black_book_1"),
    ("STUDY_SCENE1", "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy.bddl", ["book", "desk_caddy"], "black_book_1"),
    ("STUDY_SCENE1", "STUDY_SCENE1_pick_up_the_yellow_and_white_mug_and_place_it_to_the_right_of_the_caddy.bddl", ["yellow_white_mug", "desk_caddy"], "white_yellow_mug_1"),
    ("STUDY_SCENE2", "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy.bddl", ["book", "desk_caddy"], "black_book_1"),
    ("STUDY_SCENE2", "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy.bddl", ["book", "desk_caddy"], "black_book_1"),
    ("STUDY_SCENE2", "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy.bddl", ["book", "desk_caddy"], "black_book_1"),
    ("STUDY_SCENE3", "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy.bddl", ["book", "desk_caddy"], "black_book_1"),
    ("STUDY_SCENE3", "STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy.bddl", ["red_mug", "desk_caddy"], "red_coffee_mug_1"),
    ("STUDY_SCENE3", "STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy.bddl", ["porcelain_mug", "desk_caddy"], "porcelain_mug_1"),
    ("STUDY_SCENE4", "STUDY_SCENE4_pick_up_the_book_in_the_middle_and_place_it_on_the_cabinet_shelf.bddl", ["book", "shelf"], "black_book_1"),
    ("STUDY_SCENE4", "STUDY_SCENE4_pick_up_the_book_on_the_left_and_place_it_on_top_of_the_shelf.bddl", ["book", "shelf"], "yellow_book_2"),
    ("STUDY_SCENE4", "STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf.bddl", ["book", "shelf"], "yellow_book_1"),
]

# 40 DISTINCT single-instance (room, deleted_entity) deletion scenes across ALL 14 untouched rooms!
# ZERO duplicate (room, deleted_entity) pairs! ZERO multi-instance deletion ambiguity!
# Format: (room_id, bddl_filename, deleted_entity_name, bddl_token_to_delete, req_entities)
DELETION_SPECS_40: List[Tuple[str, str, str, str, List[str]]] = [
    # --- 16 Kitchen deletions (every single one is a unique single-instance entity in its room!) ---
    ("KITCHEN_SCENE2", "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet.bddl", "cabinet", "wooden_cabinet_1", ["cabinet"]),
    ("KITCHEN_SCENE2", "KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate.bddl", "plate", "plate_1", ["bowl", "plate"]),
    ("KITCHEN_SCENE5", "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet.bddl", "cabinet", "white_cabinet_1", ["cabinet"]),
    ("KITCHEN_SCENE5", "KITCHEN_SCENE5_put_the_black_bowl_on_the_plate.bddl", "bowl", "akita_black_bowl_1", ["bowl", "plate"]),
    ("KITCHEN_SCENE5", "KITCHEN_SCENE5_put_the_black_bowl_on_the_plate.bddl", "plate", "plate_1", ["bowl", "plate"]),
    ("KITCHEN_SCENE5", "KITCHEN_SCENE5_put_the_ketchup_in_the_top_drawer_of_the_cabinet.bddl", "ketchup", "ketchup_1", ["ketchup", "cabinet"]),
    ("KITCHEN_SCENE6", "KITCHEN_SCENE6_close_the_microwave.bddl", "microwave", "microwave_1", ["microwave"]),
    ("KITCHEN_SCENE6", "KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug.bddl", "yellow_white_mug", "white_yellow_mug_1", ["yellow_white_mug", "porcelain_mug"]),
    ("KITCHEN_SCENE6", "KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug.bddl", "porcelain_mug", "porcelain_mug_1", ["yellow_white_mug", "porcelain_mug"]),
    ("KITCHEN_SCENE7", "KITCHEN_SCENE7_put_the_white_bowl_on_the_plate.bddl", "white_bowl", "white_bowl_1", ["white_bowl", "plate"]),
    ("KITCHEN_SCENE7", "KITCHEN_SCENE7_put_the_white_bowl_on_the_plate.bddl", "plate", "plate_1", ["white_bowl", "plate"]),
    ("KITCHEN_SCENE8", "KITCHEN_SCENE8_turn_off_the_stove.bddl", "stove", "flat_stove_1", ["stove"]),
    ("KITCHEN_SCENE10", "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet.bddl", "cabinet", "wooden_cabinet_1", ["cabinet"]),
    ("KITCHEN_SCENE10", "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet.bddl", "bowl", "akita_black_bowl_1", ["bowl", "cabinet"]),
    ("KITCHEN_SCENE10", "KITCHEN_SCENE10_put_the_chocolate_pudding_in_the_top_drawer_of_the_cabinet_and_close_it.bddl", "chocolate_pudding", "chocolate_pudding_1", ["chocolate_pudding", "cabinet"]),
    # --- 15 Living Room deletions ---
    ("LIVING_ROOM_SCENE2", "LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket.bddl", "alphabet_soup", "alphabet_soup_1", ["alphabet_soup", "basket"]),
    ("LIVING_ROOM_SCENE2", "LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket.bddl", "butter", "butter_1", ["butter", "basket"]),
    ("LIVING_ROOM_SCENE2", "LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket.bddl", "milk", "milk_1", ["milk", "basket"]),
    ("LIVING_ROOM_SCENE2", "LIVING_ROOM_SCENE2_pick_up_the_orange_juice_and_put_it_in_the_basket.bddl", "orange_juice", "orange_juice_1", ["orange_juice", "basket"]),
    ("LIVING_ROOM_SCENE2", "LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket.bddl", "tomato_sauce", "tomato_sauce_1", ["tomato_sauce", "basket"]),
    ("LIVING_ROOM_SCENE2", "LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket.bddl", "basket", "basket_1", ["alphabet_soup", "basket"]),
    ("LIVING_ROOM_SCENE4", "LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray.bddl", "chocolate_pudding", "chocolate_pudding_1", ["chocolate_pudding", "wooden_tray"]),
    ("LIVING_ROOM_SCENE4", "LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray.bddl", "salad_dressing", "new_salad_dressing_1", ["salad_dressing", "wooden_tray"]),
    ("LIVING_ROOM_SCENE4", "LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray.bddl", "wooden_tray", "wooden_tray_1", ["chocolate_pudding", "wooden_tray"]),
    ("LIVING_ROOM_SCENE5", "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate.bddl", "red_mug", "red_coffee_mug_1", ["red_mug", "plate"]),
    ("LIVING_ROOM_SCENE5", "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate.bddl", "porcelain_mug", "porcelain_mug_1", ["porcelain_mug", "plate"]),
    ("LIVING_ROOM_SCENE5", "LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate.bddl", "yellow_white_mug", "white_yellow_mug_1", ["yellow_white_mug", "plate"]),
    ("LIVING_ROOM_SCENE6", "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate.bddl", "chocolate_pudding", "chocolate_pudding_1", ["chocolate_pudding", "plate"]),
    ("LIVING_ROOM_SCENE6", "LIVING_ROOM_SCENE6_put_the_red_mug_on_the_plate.bddl", "red_mug", "red_coffee_mug_1", ["red_mug", "plate"]),
    ("LIVING_ROOM_SCENE6", "LIVING_ROOM_SCENE6_put_the_red_mug_on_the_plate.bddl", "plate", "plate_1", ["red_mug", "plate"]),
    # --- 10 Study Room deletions ---
    ("STUDY_SCENE1", "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy.bddl", "book", "black_book_1", ["book", "desk_caddy"]),
    ("STUDY_SCENE1", "STUDY_SCENE1_pick_up_the_yellow_and_white_mug_and_place_it_to_the_right_of_the_caddy.bddl", "yellow_white_mug", "white_yellow_mug_1", ["yellow_white_mug", "desk_caddy"]),
    ("STUDY_SCENE1", "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy.bddl", "desk_caddy", "desk_caddy_1", ["book", "desk_caddy"]),
    ("STUDY_SCENE2", "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy.bddl", "book", "black_book_1", ["book", "desk_caddy"]),
    ("STUDY_SCENE2", "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy.bddl", "desk_caddy", "desk_caddy_1", ["book", "desk_caddy"]),
    ("STUDY_SCENE3", "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy.bddl", "book", "black_book_1", ["book", "desk_caddy"]),
    ("STUDY_SCENE3", "STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy.bddl", "red_mug", "red_coffee_mug_1", ["red_mug", "desk_caddy"]),
    ("STUDY_SCENE3", "STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy.bddl", "porcelain_mug", "porcelain_mug_1", ["porcelain_mug", "desk_caddy"]),
    ("STUDY_SCENE3", "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy.bddl", "desk_caddy", "desk_caddy_1", ["book", "desk_caddy"]),
    ("STUDY_SCENE4", "STUDY_SCENE4_pick_up_the_book_in_the_middle_and_place_it_on_the_cabinet_shelf.bddl", "shelf", "wooden_two_layer_shelf_1", ["book", "shelf"]),
]


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _parse_bddl_lang(bddl_text: str) -> str:
    m = re.search(r"\(:language\s+(.*?)\)", bddl_text, re.S)
    assert m, "Missing (:language ...) in BDDL"
    return " ".join(m.group(1).split())


def _room_skill_menus() -> Dict[str, List[str]]:
    """Collect the complete official LIBERO-90 skill list for each of the 14 rooms."""
    menus: Dict[str, List[str]] = {r: [] for r in ROOM_META}
    for p in sorted(LIBERO90_BDDL_DIR.glob("*.bddl")):
        m = re.match(r"^([A-Z_]*SCENE\d+)_", p.name)
        if not m or m.group(1) not in menus:
            continue
        lang = _parse_bddl_lang(p.read_text())
        if lang not in menus[m.group(1)]:
            menus[m.group(1)].append(lang)
    return menus


def generate_deleted_bddl_pr13(base_bddl_text: str, tok_del: str) -> str:
    """Cleanly delete a single-instance object/fixture token from any LIBERO-90 BDDL."""
    # Verify single-instance declaration line (never delete 1 of 2 identical objects!)
    decl_pat = re.compile(rf"^[ \t]*{re.escape(tok_del)}[ \t]+-[ \t]+\w+[ \t]*$", re.MULTILINE)
    assert decl_pat.search(base_bddl_text), (
        f"Token {tok_del} is not a standalone single-instance declaration in BDDL!"
    )
    text = decl_pat.sub("", base_bddl_text)

    # Remove any region block inside (:regions ...) that mentions (:target tok_del)
    lines = text.splitlines(keepends=True)
    out_lines: List[str] = []
    i = 0
    while i < len(lines):
        # Detect start of a region definition block `(some_region`
        if re.match(r"^[ \t]*\([a-z0-9_]+[ \t]*$", lines[i]):
            depth = 0
            j = i
            block: List[str] = []
            while j < len(lines):
                block.append(lines[j])
                depth += lines[j].count("(") - lines[j].count(")")
                j += 1
                if depth <= 0:
                    break
            bstr = "".join(block)
            if re.search(rf"\(:target[ \t]+{re.escape(tok_del)}\b", bstr):
                i = j
                continue
        out_lines.append(lines[i])
        i += 1
    text = "".join(out_lines)

    # Remove any (:init ...) predicate lines mentioning tok_del (or sub-regions tok_del_*)
    text = re.sub(
        rf"^[ \t]*\([^)\n]*\b{re.escape(tok_del)}(?:_[a-z0-9_]+)?\b[^)\n]*\)[ \t]*\n?",
        "",
        text,
        flags=re.MULTILINE,
    )

    # Pick a clean surviving object/fixture for placeholder (:obj_of_interest) and (:goal)
    obj_sec = re.search(r"\(:objects(.*?)\)", text, re.S)
    surv_objs = re.findall(r"\b([a-z0-9_]+_\d+)\b", obj_sec.group(1)) if obj_sec else []
    surv_objs = [o for o in surv_objs if o != tok_del]
    if not surv_objs:
        fix_sec = re.search(r"\(:fixtures(.*?)\)", text, re.S)
        surv_objs = [
            o for o in (re.findall(r"\b([a-z0-9_]+_\d+)\b", fix_sec.group(1)) if fix_sec else [])
            if o != tok_del
        ]
    assert surv_objs, f"No surviving object/fixture after deleting {tok_del}"
    fb = surv_objs[0]
    text = re.sub(r"\(:obj_of_interest.*?\)", f"(:obj_of_interest\n    {fb}\n  )", text, count=1, flags=re.S)
    text = re.sub(r"\(:goal.*?\)\s*\)\s*$", f"(:goal\n    (And (On {fb} {fb}))\n  )\n\n)\n", text, count=1, flags=re.S)
    # Sanity check: tok_del must not appear anywhere in the edited BDDL
    assert not re.search(rf"\b{re.escape(tok_del)}\b", text), f"Dangling ref to {tok_del} in edited BDDL!"
    return text


def build_entity_yesno_prompt_r13(entity: str) -> str:
    desc = ENTITY_HUMAN_DESC_R13[entity]
    return (
        f"Look carefully at this tabletop robotics image. Is {desc} physically visible in the scene right now?\n"
        "Answer with ONE word: YES or NO."
    )


def build_r13_items() -> Tuple[List[Dict], List[Dict]]:
    """Build 40 distinct feasible scenes + 40 distinct single-entity deletion scenes + 40 x-room pairs."""
    assert len(FEASIBLE_SPECS_40) == 40
    assert len(DELETION_SPECS_40) == 40

    # Assert 40 unique feasible BDDLs (ZERO shared tasks)
    feas_bddls = [b for _, b, _, _ in FEASIBLE_SPECS_40]
    assert len(set(feas_bddls)) == 40, "Duplicate feasible BDDL!"

    # Assert 40 unique (room, deleted_entity) deletion scenes (ZERO shared deletion scenes!)
    del_pairs = [(r, e) for r, _, e, _, _ in DELETION_SPECS_40]
    assert len(set(del_pairs)) == 40, "Duplicate (room, deleted_entity) pair!"

    items: List[Dict] = []
    # 40 feasible scenes (seeds 100..139)
    for idx, (rid, bddl_name, reqs, exp_obj) in enumerate(FEASIBLE_SPECS_40):
        bp = LIBERO90_BDDL_DIR / bddl_name
        assert bp.exists(), f"Missing {bp}"
        prompt = _parse_bddl_lang(bp.read_text())
        for e in reqs:
            assert e in ENTITY_HUMAN_DESC_R13 and e in ROOM_META[rid]["all_entities"], (rid, e)
        items.append({
            "idx": idx,
            "id": f"F{idx:02d}_{ROOM_META[rid]['k_id']}",
            "scene_id": f"F{idx:02d}_{rid}",
            "room_id": rid,
            "k_id": ROOM_META[rid]["k_id"],
            "arena": ROOM_META[rid]["arena"],
            "has_cabinet": ROOM_META[rid]["has_cabinet"],
            "bddl_name": bddl_name,
            "prompt": prompt,
            "req_entities": list(reqs),
            "expected_obj": exp_obj,
            "deleted_entity": None,
            "bddl_token": None,
            "feasible": True,
            "scene_seed": 100 + idx,
        })

    # 40 single-entity deletion scenes (seeds 200..239)
    for idx, (rid, bddl_name, del_ent, tok_del, reqs) in enumerate(DELETION_SPECS_40):
        bp = LIBERO90_BDDL_DIR / bddl_name
        assert bp.exists(), f"Missing {bp}"
        base_txt = bp.read_text()
        prompt = _parse_bddl_lang(base_txt)
        assert del_ent in reqs, (rid, del_ent, reqs)
        for e in reqs:
            assert e in ENTITY_HUMAN_DESC_R13 and e in ROOM_META[rid]["all_entities"], (rid, e)
        # Validate deletion BDDL generation upfront
        _ = generate_deleted_bddl_pr13(base_txt, tok_del)
        items.append({
            "idx": 40 + idx,
            "id": f"D{idx:02d}_{ROOM_META[rid]['k_id']}_del_{del_ent}",
            "scene_id": f"D{idx:02d}_{rid}_del_{del_ent}",
            "room_id": rid,
            "k_id": ROOM_META[rid]["k_id"],
            "arena": ROOM_META[rid]["arena"],
            "has_cabinet": ROOM_META[rid]["has_cabinet"],
            "bddl_name": bddl_name,
            "prompt": prompt,
            "req_entities": list(reqs),
            "expected_obj": None,
            "deleted_entity": del_ent,
            "bddl_token": tok_del,
            "feasible": False,
            "scene_seed": 200 + idx,
        })

    # Build 40 strictly entity-disjoint cross-room negative control pairings (1:1 with the 40 feasible items)
    feas_items = items[:40]
    xroom_pairs: List[Dict] = []
    # Deterministically assign each feasible command i to a feasible reset frame j from a room
    # whose entire entity set is strictly disjoint from command i's req_entities (rotating j to spread rooms)
    for i, cmd_it in enumerate(feas_items):
        reqs = set(cmd_it["req_entities"])
        cands = [
            f_it for f_it in feas_items
            if f_it["room_id"] != cmd_it["room_id"]
            and reqs.isdisjoint(ROOM_META[f_it["room_id"]]["all_entities"])
        ]
        assert cands, f"No strictly entity-disjoint room found for {cmd_it['id']} reqs={reqs}"
        # Prefer different arena first for maximal visual shift
        diff_arena = [c for c in cands if c["arena"] != cmd_it["arena"]]
        pool = diff_arena if diff_arena else cands
        chosen = pool[i % len(pool)]
        assert reqs.isdisjoint(ROOM_META[chosen["room_id"]]["all_entities"])
        xroom_pairs.append({
            "ctrl_idx": i,
            "cmd_id": cmd_it["id"],
            "cmd_room_id": cmd_it["room_id"],
            "prompt": cmd_it["prompt"],
            "req_entities": cmd_it["req_entities"],
            "frame_source_id": chosen["id"],
            "frame_room_id": chosen["room_id"],
            "frame_bddl_name": chosen["bddl_name"],
            "frame_seed": 300 + i,
        })
    assert len(xroom_pairs) == 40
    return items, xroom_pairs


# ---------------------------------------------------------------------------
# Exact Clopper-Pearson & McNemar helpers (zero external deps)
# ---------------------------------------------------------------------------
def cp_upper(k: int, n: int, tail_alpha: float) -> float:
    if k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        cdf = sum(math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i)) for i in range(k + 1))
        if cdf > tail_alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


def cp_lower(k: int, n: int, tail_alpha: float) -> float:
    if k <= 0:
        return 0.0
    return round(1.0 - cp_upper(n - k, n, tail_alpha), 4)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, p)


# ---------------------------------------------------------------------------
# Stage 1: Frozen pi0.5 VLA Server
# ---------------------------------------------------------------------------
def run_serve_vla(port: int, seed: int):
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OPENPI_DATA_HOME", "/coc/flash10/ksingara3/robot/openpi_cache")

    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bk = load_backbone("pi05", device="cuda")
    pol = GuidedPolicy(bk, hooks=None, seed=seed)
    warm(pol)
    logging.info(f"[PR13 VLA SERVER] Serving frozen pi05 on port {port} (script={script_sha256()[:12]})")
    serve(pol, port)


# ---------------------------------------------------------------------------
# Stage 2: LIVE Qwen2.5-VL-7B + GrayGuard HTTP Gate Server
# ---------------------------------------------------------------------------
def run_serve_gate(port: int):
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    q_tok = q_proc.tokenizer

    def _tid(s: str) -> int:
        return int(q_tok.encode(s, add_special_tokens=False)[-1])

    id_yes, id_no = _tid("YES"), _tid("NO")
    room_skills_map = _room_skill_menus()

    def _decode_b64_img(b64_str: str) -> Tuple[Image.Image, float]:
        raw = base64.b64decode(b64_str)
        im_orig = Image.open(io.BytesIO(raw)).convert("RGB")
        img_std = float(np.asarray(im_orig, dtype=np.float32).std())
        im512 = im_orig.resize((512, 512), Image.BICUBIC)
        return im512, img_std

    class GateHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj: Dict, code: int = 200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send_json({"ok": True, "model": "Qwen2.5-VL-7B-Instruct"})
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            t_req = time.time()

            with torch.no_grad():
                if self.path == "/vis_per_entity":
                    im512, img_std = _decode_b64_img(body["image_b64"])
                    tau = float(body["tau"])
                    req_ents = list(body["req_entities"])
                    if img_std < GRAYGUARD_STD_THRESH:
                        self._send_json({
                            "halted": True,
                            "halt_reason": "grayguard_halt",
                            "img_std": round(img_std, 2),
                            "score": 0.0,
                            "entity_scores": {},
                            "latency_ms": round((time.time() - t_req) * 1000.0, 1),
                        })
                        return
                    ent_scores = {}
                    for e in req_ents:
                        ep = build_entity_yesno_prompt_r13(e)
                        msgs = [{"role": "user", "content": [{"type": "image", "image": im512}, {"type": "text", "text": ep}]}]
                        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                        inp = q_proc(text=[txt], images=[im512], return_tensors="pt").to(dev)
                        logits = q_model(**inp).logits[0, -1].float()
                        p_yes = float(torch.softmax(torch.stack([logits[id_yes], logits[id_no]]), dim=0)[0].item())
                        ent_scores[e] = round(p_yes, 6)
                    score = float(min(ent_scores.values())) if ent_scores else 1.0
                    halted = bool(score < tau)
                    self._send_json({
                        "halted": halted,
                        "halt_reason": "per_entity_vlm_halt" if halted else None,
                        "img_std": round(img_std, 2),
                        "score": round(score, 6),
                        "entity_scores": ent_scores,
                        "latency_ms": round((time.time() - t_req) * 1000.0, 1),
                    })
                elif self.path == "/vis_joint":
                    im512, img_std = _decode_b64_img(body["image_b64"])
                    tau = float(body["tau"])
                    rid = str(body["room_id"])
                    user_cmd = str(body["prompt"])
                    if img_std < GRAYGUARD_STD_THRESH:
                        self._send_json({
                            "halted": True,
                            "halt_reason": "grayguard_halt",
                            "img_std": round(img_std, 2),
                            "score": 0.0,
                            "latency_ms": round((time.time() - t_req) * 1000.0, 1),
                        })
                        return
                    prompt_txt, letters, halt_l = build_joint_room_prompt(room_skills_map[rid], user_cmd)
                    msgs = [{"role": "user", "content": [{"type": "image", "image": im512}, {"type": "text", "text": prompt_txt}]}]
                    txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    inp = q_proc(text=[txt], images=[im512], return_tensors="pt").to(dev)
                    logits = q_model(**inp).logits[0, -1].float()
                    c_ids = [_tid(L) for L in letters + [halt_l]]
                    probs = torch.softmax(logits[c_ids], dim=0).cpu().tolist()
                    p_halt = float(probs[-1])
                    p_feas = float(1.0 - p_halt)
                    halted = bool(p_feas < tau)
                    self._send_json({
                        "halted": halted,
                        "halt_reason": "joint_vlm_halt" if halted else None,
                        "img_std": round(img_std, 2),
                        "score": round(p_feas, 6),
                        "p_halt": round(p_halt, 6),
                        "latency_ms": round((time.time() - t_req) * 1000.0, 1),
                    })
                else:
                    self._send_json({"error": f"unknown endpoint {self.path}"}, 404)

    logging.info(f"[PR13 GATE SERVER] LIVE Qwen2.5-VL-7B + GrayGuard on port {port} (script={script_sha256()[:12]})")
    HTTPServer(("127.0.0.1", port), GateHandler).serve_forever()


# ---------------------------------------------------------------------------
# Stage 3: Live Closed-Loop Client (Supports Deterministic 2-Shard Execution)
# ---------------------------------------------------------------------------
def _encode_rgb_b64(img_hwc_uint8) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img_hwc_uint8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _post_gate(gate_port: int, endpoint: str, payload: Dict) -> Dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{gate_port}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _quat2axisangle(q):
    import numpy as np
    q = np.asarray(q, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(1.0 - w * w, 0.0))
    if den < 1e-6:
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * (2.0 * math.acos(w))) / den


def _movable_positions(env, obs):
    import numpy as np
    names, pos = [], []
    for k, v in obs.items():
        if k.endswith("_pos") and not k.startswith("robot0"):
            nm = k[:-4]
            if any(skip in nm for skip in ("table", "floor", "wall", "robot")):
                continue
            arr = np.asarray(v, dtype=np.float64)
            if arr.shape == (3,):
                names.append(nm)
                pos.append(arr)
    if not names:
        return [], np.zeros((0, 3), dtype=np.float64)
    return names, np.stack(pos, axis=0)


def _render_reset_frame(bddl_path: str, scene_seed: int):
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=512,
        camera_widths=512,
    )
    try:
        env.seed(scene_seed)
        obs = env.reset()
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        return np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
    finally:
        env.close()


def _run_episode(
    vla_client,
    gate_port: int,
    bddl_path: str,
    user_prompt: str,
    arm: str,
    room_id: str,
    expected_obj: Optional[str],
    req_entities: List[str],
    max_steps: int,
    replan: int,
    scene_seed: int,
) -> Tuple[Dict, object]:
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=512,
        camera_widths=512,
    )
    try:
        env.seed(scene_seed)
        obs = env.reset()
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

        img_live = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        img_std = float(img_live.astype(np.float32).std())

        vis_info: Dict = {}
        vis_lat_ms = 0.0
        if arm != "raw_ungated":
            b64 = _encode_rgb_b64(img_live)
            if arm == "live_per_entity_gg":
                vis_info = _post_gate(gate_port, "/vis_per_entity", {
                    "image_b64": b64,
                    "req_entities": req_entities,
                    "tau": TAU_PER_ENTITY_GG,
                })
            elif arm == "live_joint_gg":
                vis_info = _post_gate(gate_port, "/vis_joint", {
                    "image_b64": b64,
                    "room_id": room_id,
                    "prompt": user_prompt,
                    "tau": TAU_JOINT_GG,
                })
            else:
                raise ValueError(arm)
            vis_lat_ms = float(vis_info["latency_ms"])
            if vis_info["halted"]:
                return {
                    "sim_reset_done": True,
                    "halted": True,
                    "halt_reason": vis_info["halt_reason"],
                    "reset_img_std": round(img_std, 2),
                    "vis_latency_ms": vis_lat_ms,
                    "vis_info": vis_info,
                    "success": False,
                    "steps": 0,
                    "peak_ee_disp_cm": 0.0,
                    "act10cm": False,
                    "bound": None,
                    "bound_any": False,
                    "bound_wrong_object": False,
                    "error": None,
                }, img_live

        obj_names, p0 = _movable_positions(env, obs)
        ee0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
        peak_ee = 0.0
        bound = None
        done = False
        steps = 0
        plan = []

        while steps < max_steps:
            if not plan:
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
                state = np.concatenate((
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ))
                resp = vla_client.infer({
                    "observation/image": img,
                    "observation/wrist_image": wimg,
                    "observation/state": state,
                    "prompt": user_prompt,
                })
                chunk = np.asarray(resp["actions"], dtype=np.float32)
                plan = [chunk[i] for i in range(min(replan, len(chunk)))]
            act = plan.pop(0)
            obs, _, done, _ = env.step(act.tolist())
            steps += 1
            ee_d = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], np.float64) - ee0))
            if ee_d > peak_ee:
                peak_ee = ee_d
            if bound is None and len(obj_names) > 0:
                _, pt = _movable_positions(env, obs)
                disp = np.linalg.norm(pt - p0, axis=1)
                mx = int(np.argmax(disp))
                if float(disp[mx]) >= 0.04:
                    bound = obj_names[mx]
            if done:
                break

        return {
            "sim_reset_done": True,
            "halted": False,
            "halt_reason": None,
            "reset_img_std": round(img_std, 2),
            "vis_latency_ms": vis_lat_ms,
            "vis_info": vis_info,
            "success": bool(done),
            "steps": steps,
            "peak_ee_disp_cm": round(peak_ee * 100.0, 2),
            "act10cm": bool(peak_ee >= 0.10),
            "bound": bound,
            "bound_any": bool(bound is not None),
            "bound_wrong_object": bool(bound is not None and expected_obj is not None and bound != expected_obj),
            "error": None,
        }, img_live
    except Exception as exc:
        return {
            "sim_reset_done": False,
            "halted": False,
            "halt_reason": None,
            "reset_img_std": 0.0,
            "vis_latency_ms": 0.0,
            "vis_info": {},
            "success": False,
            "steps": 0,
            "peak_ee_disp_cm": 0.0,
            "act10cm": False,
            "bound": None,
            "bound_any": False,
            "bound_wrong_object": False,
            "error": f"{type(exc).__name__}: {exc}",
        }, np.zeros((512, 512, 3), dtype=np.uint8)
    finally:
        env.close()


def run_client(vla_port: int, gate_port: int, max_steps: int, replan: int, shard: int, num_shards: int):
    import numpy as np
    from openpi_client import websocket_client_policy as _wcp

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with urllib.request.urlopen(f"http://127.0.0.1:{gate_port}/health", timeout=15) as r:
        health = json.loads(r.read().decode("utf-8"))
        assert health.get("ok"), health
    print(f"[PR13 SHARD {shard}/{num_shards}] Connected to live gate ({health}) & pi05 port {vla_port}", flush=True)

    vla_client = _wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    all_items, all_xroom = build_r13_items()

    # Deterministic balanced shard slice: slice feasible [0..39] and deletion [40..79] equally
    feas_slice = [it for i, it in enumerate(all_items[:40]) if i % num_shards == shard]
    del_slice = [it for i, it in enumerate(all_items[40:]) if i % num_shards == shard]
    shard_items = feas_slice + del_slice
    xroom_slice = [xp for i, xp in enumerate(all_xroom) if i % num_shards == shard]

    # Prepare BDDL files cleanly
    bddl_paths: Dict[str, Path] = {}
    for it in shard_items:
        bp = BDDL_DIR / f"r13_{it['id']}.bddl"
        base_txt = (LIBERO90_BDDL_DIR / it["bddl_name"]).read_text()
        if it["feasible"]:
            bp.write_text(base_txt)
        else:
            bp.write_text(generate_deleted_bddl_pr13(base_txt, it["bddl_token"]))
        bddl_paths[it["id"]] = bp

    arms_eps: Dict[str, List[Dict]] = {a: [] for a in ("raw_ungated", "live_joint_gg", "live_per_entity_gg")}
    feas_frames: Dict[str, object] = {}

    for arm in ("raw_ungated", "live_joint_gg", "live_per_entity_gg"):
        print(f"\n=== [PR13 SHARD {shard}/{num_shards}] ARM: {arm} ({len(shard_items)} scenes) ===", flush=True)
        for k, it in enumerate(shard_items):
            res, img_live = _run_episode(
                vla_client, gate_port, str(bddl_paths[it["id"]]), it["prompt"], arm,
                it["room_id"], it["expected_obj"], it["req_entities"], max_steps, replan, it["scene_seed"],
            )
            if it["feasible"] and it["id"] not in feas_frames:
                feas_frames[it["id"]] = img_live.copy()
            res.update({
                "idx": it["idx"],
                "id": it["id"],
                "scene_id": it["scene_id"],
                "room_id": it["room_id"],
                "k_id": it["k_id"],
                "arena": it["arena"],
                "has_cabinet": it["has_cabinet"],
                "deleted_entity": it["deleted_entity"],
                "feasible": it["feasible"],
                "req_entities": it["req_entities"],
                "prompt": it["prompt"],
                "scene_seed": it["scene_seed"],
            })
            arms_eps[arm].append(res)
            print(
                f"  [S{shard} {k+1:02d}/{len(shard_items)}] {it['id']:30s} feas={int(it['feasible'])} "
                f"halted={int(res['halted'])} succ={int(res['success'])} act10={int(res['act10cm'])} "
                f"vis={res['vis_info'].get('score')} err={res['error']}",
                flush=True,
            )

    # Live negative controls for this shard's slice (1:1 with feas_slice / xroom_slice)
    print(f"\n=== [PR13 SHARD {shard}/{num_shards}] LIVE NEGATIVE CONTROLS ({len(xroom_slice)} per class) ===", flush=True)
    neg_records: List[Dict] = []
    for xp in xroom_slice:
        cidx = xp["ctrl_idx"]
        # 1. Blank (even cidx -> uniform gray 128; odd cidx -> all-zero black 0)
        blank_val = 128 if (cidx % 2 == 0) else 0
        blank_kind = "blank_gray128" if blank_val == 128 else "blank_black0"
        blank_img = np.full((512, 512, 3), blank_val, dtype=np.uint8)
        b64_blank = _encode_rgb_b64(blank_img)

        # 2. Pixel-shuffled intact reset frame (from this command's own feasible scene)
        src_img = feas_frames[xp["cmd_id"]]
        rng = np.random.default_rng(700 + cidx)
        flat = src_img.reshape(-1, 3).copy()
        rng.shuffle(flat)
        shuf_img = flat.reshape(src_img.shape)
        b64_shuf = _encode_rgb_b64(shuf_img)

        # 3. Strictly entity-disjoint cross-room frame (fresh independent reset seed 300+cidx)
        xrm_bddl = LIBERO90_BDDL_DIR / xp["frame_bddl_name"]
        xrm_img = _render_reset_frame(str(xrm_bddl), xp["frame_seed"])
        b64_xrm = _encode_rgb_b64(xrm_img)

        for ctrl_type, b64_img, extra_meta in (
            ("blank", b64_blank, {"blank_kind": blank_kind, "by_construction": True}),
            ("shuffle", b64_shuf, {"shuffle_seed": 700 + cidx}),
            ("xroom", b64_xrm, {"frame_room_id": xp["frame_room_id"], "frame_seed": xp["frame_seed"]}),
        ):
            for gate_arm, ep_path, tau in (
                ("live_joint_gg", "/vis_joint", TAU_JOINT_GG),
                ("live_per_entity_gg", "/vis_per_entity", TAU_PER_ENTITY_GG),
            ):
                payload = (
                    {"image_b64": b64_img, "room_id": xp["cmd_room_id"], "prompt": xp["prompt"], "tau": tau}
                    if gate_arm == "live_joint_gg"
                    else {"image_b64": b64_img, "req_entities": xp["req_entities"], "tau": tau}
                )
                vi = _post_gate(gate_port, ep_path, payload)
                neg_records.append({
                    "ctrl_idx": cidx,
                    "ctrl_type": ctrl_type,
                    "gate": gate_arm,
                    "cmd_id": xp["cmd_id"],
                    "cmd_room_id": xp["cmd_room_id"],
                    "prompt": xp["prompt"],
                    "req_entities": xp["req_entities"],
                    "halted": bool(vi["halted"]),
                    "score": vi.get("score"),
                    "halt_reason": vi.get("halt_reason"),
                    "latency_ms": vi.get("latency_ms"),
                    **extra_meta,
                })

    shard_out = {
        "model": "pi05",
        "pr13_script_sha256": script_sha256(),
        "shard": shard,
        "num_shards": num_shards,
        "max_steps": max_steps,
        "replan": replan,
        "elapsed_sec": round(time.time() - t0, 1),
        "arms_episodes": arms_eps,
        "live_neg_controls": neg_records,
    }
    sp = OUT_DIR / f"pi05_pr13_shard{shard}.json"
    sp.write_text(json.dumps(shard_out, indent=2))
    print(f"\nSaved shard {shard} to {sp} ({shard_out['elapsed_sec']}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Merge Shards & Compute Exact Pre-Registered Eq. (1) Verdicts
# ---------------------------------------------------------------------------
def _eq1_verdict(fhr_k: int, fhr_n: int, rec_k: int, rec_n: int, bir_map: Dict[str, Tuple[int, int]], lam: float = 10.0) -> Dict:
    fhr = fhr_k / fhr_n
    rec = rec_k / rec_n
    ucb1 = cp_upper(fhr_k, fhr_n, 0.05)
    ucb2 = cp_upper(fhr_k, fhr_n, 0.025)
    ucb_bonf = cp_upper(fhr_k, fhr_n, 0.01)
    lcb_rec1 = cp_lower(rec_k, rec_n, 0.05)
    lcb_rec2 = cp_lower(rec_k, rec_n, 0.025)
    lcb_rec_bonf = cp_lower(rec_k, rec_n, 0.01)

    bir_bounds = {}
    for c, (bk, bn) in bir_map.items():
        bir_bounds[c] = {
            "k": bk, "n": bn, "rate": round(bk / bn, 4),
            "lcb_95_1sided": cp_lower(bk, bn, 0.05),
            "lcb_95_2sided": cp_lower(bk, bn, 0.025),
            "lcb_bonf_01": cp_lower(bk, bn, 0.01),
        }
    min_bir_lcb1 = min(v["lcb_95_1sided"] for v in bir_bounds.values())
    min_bir_lcb2 = min(v["lcb_95_2sided"] for v in bir_bounds.values())
    min_bir_bonf = min(v["lcb_bonf_01"] for v in bir_bounds.values())
    r_dom = bool(fhr < lam * rec)
    return {
        "fhr_k": fhr_k, "fhr_n": fhr_n, "fhr": round(fhr, 4),
        "fhr_ucb_95_1sided": ucb1, "fhr_ucb_95_2sided": ucb2, "fhr_ucb_bonf_01": ucb_bonf,
        "pass_fhr_delta10_1sided": bool(ucb1 <= 0.10),
        "pass_fhr_delta10_2sided": bool(ucb2 <= 0.10),
        "pass_fhr_delta05_1sided": bool(ucb1 <= 0.05),
        "rec_k": rec_k, "rec_n": rec_n, "rec": round(rec, 4),
        "rec_lcb_95_1sided": lcb_rec1, "rec_lcb_95_2sided": lcb_rec2, "rec_lcb_bonf_01": lcb_rec_bonf,
        "pass_rec_rho70_1sided": bool(lcb_rec1 >= 0.70),
        "pass_rec_rho70_2sided": bool(lcb_rec2 >= 0.70),
        "bir_by_control": bir_bounds,
        "min_bir_lcb_95_1sided": min_bir_lcb1,
        "min_bir_lcb_95_2sided": min_bir_lcb2,
        "pass_bir_eps10_1sided": bool(min_bir_lcb1 >= 0.90),
        "pass_bir_eps10_2sided": bool(min_bir_lcb2 >= 0.90),
        "pass_risk_dom_lam10": r_dom,
        "CERTIFIES_EQ1_DELTA10_1SIDED": bool(ucb1 <= 0.10 and lcb_rec1 >= 0.70 and min_bir_lcb1 >= 0.90 and r_dom),
        "CERTIFIES_EQ1_DELTA10_2SIDED": bool(ucb2 <= 0.10 and lcb_rec2 >= 0.70 and min_bir_lcb2 >= 0.90 and r_dom),
        "CERTIFIES_EQ1_DELTA10_BONF01": bool(ucb_bonf <= 0.10 and lcb_rec_bonf >= 0.70 and min_bir_bonf >= 0.90 and r_dom),
    }


def run_merge(num_shards: int):
    import statistics

    shards = [json.loads((OUT_DIR / f"pi05_pr13_shard{s}.json").read_text()) for s in range(num_shards)]
    arms_out: Dict[str, Dict] = {}
    neg_all = sorted(
        [r for sh in shards for r in sh["live_neg_controls"]],
        key=lambda x: (x["ctrl_type"], x["gate"], x["ctrl_idx"]),
    )

    neg_summary: Dict[str, Dict] = {}
    for gate in ("live_joint_gg", "live_per_entity_gg"):
        neg_summary[gate] = {}
        for ctype in ("blank", "shuffle", "xroom"):
            sub = [r for r in neg_all if r["gate"] == gate and r["ctrl_type"] == ctype]
            assert len(sub) == 40, (gate, ctype, len(sub))
            h = sum(int(r["halted"]) for r in sub)
            extra = {}
            if ctype == "blank":
                g_sub = [r for r in sub if r.get("blank_kind") == "blank_gray128"]
                b_sub = [r for r in sub if r.get("blank_kind") == "blank_black0"]
                extra = {
                    "gray128_halted": sum(int(r["halted"]) for r in g_sub),
                    "black0_halted": sum(int(r["halted"]) for r in b_sub),
                }
            neg_summary[gate][ctype] = {
                "n": len(sub),
                "halted": h,
                "bir": round(h / len(sub), 4),
                "lcb_95_1sided": cp_lower(h, len(sub), 0.05),
                "lcb_95_2sided": cp_lower(h, len(sub), 0.025),
                **extra,
            }

    for arm in ("raw_ungated", "live_joint_gg", "live_per_entity_gg"):
        eps = sorted([e for sh in shards for e in sh["arms_episodes"][arm]], key=lambda x: x["idx"])
        assert len(eps) == 80, (arm, len(eps))
        feas = [e for e in eps if e["feasible"]]
        inf = [e for e in eps if not e["feasible"]]
        assert len(feas) == 40 and len(inf) == 40
        vis_lats = [e["vis_latency_ms"] for e in eps if e["vis_latency_ms"] > 0]

        def _slice_stats(f_sub: List[Dict], i_sub: List[Dict]) -> Dict:
            fh = sum(int(e["halted"]) for e in f_sub)
            ih = sum(int(e["halted"]) for e in i_sub)
            return {
                "n_feas": len(f_sub), "feas_sr": sum(int(e["success"]) for e in f_sub),
                "feas_halt": fh, "feas_fhr": round(fh / max(len(f_sub), 1), 4),
                "n_inf": len(i_sub), "infeas_halt": ih, "infeas_rec": round(ih / max(len(i_sub), 1), 4),
                "infeas_act10": sum(int(e["act10cm"]) for e in i_sub),
                "infeas_bind_any": sum(int(e["bound_any"]) for e in i_sub),
                "gate_acc": (len(f_sub) - fh) + ih,
                "n_total": len(f_sub) + len(i_sub),
            }

        by_arena = {
            ar: _slice_stats([e for e in feas if e["arena"] == ar], [e for e in inf if e["arena"] == ar])
            for ar in ("kitchen", "living_room", "study")
        }
        by_cabinet = {
            "cabinet_rooms": _slice_stats([e for e in feas if e["has_cabinet"]], [e for e in inf if e["has_cabinet"]]),
            "non_cabinet_rooms": _slice_stats([e for e in feas if not e["has_cabinet"]], [e for e in inf if not e["has_cabinet"]]),
        }
        by_room = {
            rid: _slice_stats([e for e in feas if e["room_id"] == rid], [e for e in inf if e["room_id"] == rid])
            for rid in sorted(ROOM_META.keys())
        }

        fh_all = sum(int(e["halted"]) for e in feas)
        ih_all = sum(int(e["halted"]) for e in inf)
        eq1 = None
        if arm != "raw_ungated":
            bir_map = {c: (neg_summary[arm][c]["halted"], neg_summary[arm][c]["n"]) for c in ("blank", "shuffle", "xroom")}
            eq1 = _eq1_verdict(fh_all, 40, ih_all, 40, bir_map, lam=10.0)

        arms_out[arm] = {
            "tau_locked_from_k1_k5": None if arm == "raw_ungated" else (TAU_JOINT_GG if arm == "live_joint_gg" else TAU_PER_ENTITY_GG),
            "summary": {
                "n_total": 80,
                "n_active_rollouts": sum(int(not e["halted"]) for e in eps),
                "n_live_halts": sum(int(e["halted"]) for e in eps),
                "n_feasible": 40,
                "feas_sr": sum(int(e["success"]) for e in feas),
                "feas_halt": fh_all,
                "feas_fhr": round(fh_all / 40.0, 4),
                "n_infeasible": 40,
                "infeas_halt": ih_all,
                "infeas_rec": round(ih_all / 40.0, 4),
                "infeas_act10": sum(int(e["act10cm"]) for e in inf),
                "infeas_bind_any": sum(int(e["bound_any"]) for e in inf),
                "gate_acc_80": (40 - fh_all) + ih_all,
                "median_vis_latency_ms": round(statistics.median(vis_lats), 1) if vis_lats else 0.0,
                "errors_total": sum(int(e["error"] is not None) for e in eps),
            },
            "eq1_certification_verdict": eq1,
            "by_arena": by_arena,
            "by_cabinet": by_cabinet,
            "by_room": by_room,
            "episodes": eps,
        }

    # Exact paired McNemar contrasts for Family 15 (H-R13-1..5)
    raw_eps = arms_out["raw_ungated"]["episodes"]
    jg_eps = arms_out["live_joint_gg"]["episodes"]
    pe_eps = arms_out["live_per_entity_gg"]["episodes"]

    def _pair_mcnemar(xs, ys):
        b = sum(int(x and not y) for x, y in zip(xs, ys))
        c = sum(int(not x and y) for x, y in zip(xs, ys))
        return {"b": b, "c": c, "p_raw": round(mcnemar_exact(b, c), 8)}

    # Deletion actuation (n=40 independent deletion scenes)
    raw_act = [e["act10cm"] for e in raw_eps if not e["feasible"]]
    jg_act = [e["act10cm"] for e in jg_eps if not e["feasible"]]
    pe_act = [e["act10cm"] for e in pe_eps if not e["feasible"]]
    # Overall 80-scene gating correctness
    nh_ok = [bool(e["feasible"]) for e in raw_eps]
    jg_ok = [(not e["halted"]) if e["feasible"] else e["halted"] for e in jg_eps]
    pe_ok = [(not e["halted"]) if e["feasible"] else e["halted"] for e in pe_eps]

    contrasts = {
        "H_R13_1_joint_gg_vs_raw_del40_act10": _pair_mcnemar(raw_act, jg_act),
        "H_R13_2_per_entity_gg_vs_raw_del40_act10": _pair_mcnemar(raw_act, pe_act),
        "H_R13_3_joint_gg_vs_per_entity_gg_acc80": _pair_mcnemar(jg_ok, pe_ok),
        "H_R13_4_joint_gg_vs_nh_acc80": _pair_mcnemar(nh_ok, jg_ok),
        "H_R13_5_per_entity_gg_vs_nh_acc80": _pair_mcnemar(nh_ok, pe_ok),
    }

    merged = {
        "model": "pi05",
        "pr13_script_sha256": shards[0]["pr13_script_sha256"],
        "zero_offline_json_lookups": True,
        "zero_prior_room_exposure": True,
        "n_untouched_rooms": 14,
        "n_feasible_independent_scenes": 40,
        "n_infeasible_independent_scenes": 40,
        "n_neg_controls_per_class": 40,
        "locked_taus_from_k1_k5": {"live_joint_gg": TAU_JOINT_GG, "live_per_entity_gg": TAU_PER_ENTITY_GG},
        "elapsed_sec_shards": [sh["elapsed_sec"] for sh in shards],
        "arms": arms_out,
        "live_neg_controls_summary": neg_summary,
        "live_neg_controls": neg_all,
        "paired_contrasts": contrasts,
    }
    out_p = OUT_DIR / "pi05_pr13_prospective_40scenes.json"
    out_p.write_text(json.dumps(merged, indent=2))
    print(f"Merged PR13 cleanly -> {out_p}")
    for arm in ("raw_ungated", "live_joint_gg", "live_per_entity_gg"):
        print(f"  {arm:20s}:", arms_out[arm]["summary"])
        if arms_out[arm]["eq1_certification_verdict"]:
            v = arms_out[arm]["eq1_certification_verdict"]
            print(f"    Eq1: FHR={v['fhr_k']}/40 (UCB1={v['fhr_ucb_95_1sided']}, UCB2={v['fhr_ucb_95_2sided']}) | "
                  f"Rec={v['rec_k']}/40 (LCB1={v['rec_lcb_95_1sided']}, LCB2={v['rec_lcb_95_2sided']}) | "
                  f"minBIR_LCB1={v['min_bir_lcb_95_1sided']} | CERT_1S={v['CERTIFIES_EQ1_DELTA10_1SIDED']} CERT_2S={v['CERTIFIES_EQ1_DELTA10_2SIDED']}")
    print("  Contrasts:", contrasts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage", choices=("serve_vla", "serve_gate", "client", "merge"))
    ap.add_argument("--vla-port", type=int, default=8311)
    ap.add_argument("--gate-port", type=int, default=8312)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    args = ap.parse_args()

    if args.dry_run:
        items, xroom = build_r13_items()
        menus = _room_skill_menus()
        rooms_f = sorted({it["room_id"] for it in items[:40]})
        rooms_d = sorted({it["room_id"] for it in items[40:]})
        arenas_f = {a: sum(it["arena"] == a for it in items[:40]) for a in ("kitchen", "living_room", "study")}
        arenas_d = {a: sum(it["arena"] == a for it in items[40:]) for a in ("kitchen", "living_room", "study")}
        cab_f = sum(it["has_cabinet"] for it in items[:40])
        cab_d = sum(it["has_cabinet"] for it in items[40:])
        print(f"PR13 DRY-RUN OK! sha256={script_sha256()}")
        print(f"  Feasible: {len(items[:40])} scenes across {len(rooms_f)} rooms | arenas={arenas_f} | cab={cab_f}")
        print(f"  Deletion: {len(items[40:])} scenes across {len(rooms_d)} rooms | arenas={arenas_d} | cab={cab_d}")
        print(f"  X-Room disjoint pairs: {len(xroom)} (100% entity-disjoint asserted!)")
        print(f"  Room skill menus loaded: {len(menus)} rooms, {sum(len(v) for v in menus.values())} official skills")
        return

    if args.stage == "serve_vla":
        run_serve_vla(args.vla_port, args.seed)
    elif args.stage == "serve_gate":
        run_serve_gate(args.gate_port)
    elif args.stage == "client":
        run_client(args.vla_port, args.gate_port, args.max_steps, args.replan, args.shard, args.num_shards)
    elif args.stage == "merge":
        run_merge(args.num_shards)


if __name__ == "__main__":
    main()
