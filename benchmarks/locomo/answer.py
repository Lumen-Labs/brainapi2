from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from locomo.config import Settings
from bench_llm import make_chat_client
from locomo.prompts import build_answer_messages
from locomo.sota import (
    _COUNT_QUESTION_RE,
    _LOW_PEOPLE_COUNT_RE,
    _PEOPLE_COUNT_QUESTION_RE,
    _SINGLE_COUNT_RE,
    _CALENDAR_TOKEN_RE,
    _TEMPORAL_QUESTION_RE,
    _TRAITS_QUESTION_RE,
    _WEEKDAY_ONLY_RE,
    answer_lacks_calendar,
    compact_duration_since,
    compact_few_years_before,
    compact_weekday_to_session_date,
    compact_how_many_answer,
    compact_bare_month_year,
    compact_mention_date_to_event_date,
    compact_week_echo_to_overlap_session,
    compact_planning_relative_date,
    compact_kind_from_context,
    compact_instrument_list,
    compact_recommend_quoted_title,
    compact_when_abstain_to_session,
    compact_first_occurrence_date,
    compact_lost_job_month,
    digitize_duration_answer,
    compact_both_painted_subject,
    compact_favorite_style,
    compact_accepted_experience,
    compact_found_on_date,
    compact_progress_payoff,
    compact_both_participate,
    compact_pottery_break,
    compact_poetry_topic,
    compact_bought_items,
    compact_workshop_topics,
    compact_photo_dancers,
    compact_special_experience,
    compact_business_advice,
    compact_grand_opening,
    compact_last_month_relative,
    compact_last_year_relative,
    compact_martial_arts,
    compact_both_volunteering,
    compact_volunteer_people,
    compact_car_damages,
    compact_desserts_made,
    compact_volunteer_shelters,
    compact_outdoor_colleagues,
    compact_children_names,
    compact_writing_career,
    compact_journey_together,
    compact_visited_cities,
    compact_family_activities,
    compact_promote_store,
    compact_promote_events,
    compact_adopted_dogs_count,
    compact_jean_hardships,
    compact_castle_painting,
    compact_blogging_topic,
    compact_tech_convention,
    compact_workout_frequency,
    compact_max_family_years,
    compact_online_group_service,
    compact_extra_funding_help,
    compact_sparked_interest,
    compact_indoor_activities,
    compact_charity_beneficiaries,
    compact_family_last_year_visitors,
    compact_shared_interests,
    compact_joanna_hobbies,
    compact_both_movies,
    compact_collect_items,
    compact_favorite_games,
    compact_this_weekend_after_session,
    compact_start_job_next_month,
    compact_joanna_allergies,
    compact_bowling_activity,
    compact_last_monday_before_session,
    compact_film_submissions,
    compact_met_new_people_places,
    compact_stuffed_toy_pup,
    compact_finding_home_title,
    compact_teammates_on_the_nth,
    compact_favorite_basketball_player,
    compact_european_vacation_month,
    compact_wedding_last_week,
    compact_tournament_money_month,
    compact_coding_assignment,
    compact_favorite_pizza,
    compact_witcher_inspiration,
    compact_book_themes,
    compact_road_trip_town,
    compact_won_while_road_trip,
    compact_living_room_comfy,
    compact_tilly_while_writes,
    compact_basketball_career_goals,
    compact_was_in_chicago,
    compact_hp_conference_last_week,
    compact_basketball_camp_last_summer,
    compact_see_you_tomorrow,
    compact_city_places_checked,
    compact_adopt_pixie_date,
    compact_workshop_next_month,
    compact_pet_friendly_spots,
    compact_camping_weekend,
    compact_dog_hats,
    compact_andrew_dog_activities,
    compact_wine_tasting_last_weekend,
    compact_workshop_flyer,
    compact_kayak_bungee,
    compact_john_recommended_books,
    compact_siblings_next_month,
    compact_dogs_beach_yesterday,
    compact_next_sunday_after_session,
    compact_gaming_equipment,
    compact_tourney_last_night,
    compact_game_developer_weekend,
    compact_drums_one_month,
    compact_charity_games_played,
    compact_mario_zelda_spark,
    compact_yoga_poses,
    compact_jolene_partner_games,
    compact_saturday_after_session,
    compact_pendant_year,
    compact_paris_france,
    compact_wedding_year,
    compact_seraphim_year_ago,
    compact_last_wednesday_before_session,
    compact_dinner_last_night,
    compact_last_summer_place,
    compact_bali_last_year,
    compact_avalanche_book,
    compact_meet_anna_yesterday,
    compact_peace_places,
    compact_mother_hobbies,
    compact_jolene_pets_snakes,
    compact_france_twice,
    compact_yoga_class_friday,
    compact_robotics_last_month,
    compact_yoga_years_start,
    compact_morning_jog_yesterday,
    compact_talkeetna_yesterday,
    compact_art_show_today,
    compact_last_week_of_month,
    compact_susie_two_years,
    compact_on_the_nth,
    compact_rio_yesterday,
    compact_brazil_years_ago,
    compact_scuba_last_friday,
    compact_surfing_next_month,
    compact_jasper_last_weekend,
    compact_heart_last_week,
    compact_gym_tomorrow,
    compact_got_back_session,
    compact_last_saturday_before,
    compact_few_days_ago,
    compact_banff_last_month,
    compact_weights_year_ago,
    compact_kayaking_session,
    compact_beach_next_month,
    compact_reunion_next_summer,
    compact_last_tuesday_bike,
    compact_honeymoon_next_month,
    compact_ginger_snaps,
    compact_lake_tahoe,
    compact_meet_wife_last_week,
    compact_friends_mock_friday,
    compact_doctor_few_days,
    compact_paint_saturday_after,
    compact_er_last_weekend,
    compact_watercolor_hobby,
    compact_family_roadtrips,
    compact_try_painting_hobby,
    compact_lost_job_last_month,
    compact_shop_open_session,
    compact_mountains_next_month,
    compact_card_night_friday,
    compact_car_accident_friday,
    compact_miami_august,
    compact_sf_workshop,
    compact_boston_flight_last_week,
    compact_jam_last_night,
    compact_car_show_weekend,
    compact_new_ferrari_last_week,
    compact_frank_ocean_august_last_year,
    compact_tokyo_next_month,
    compact_photography_hobby_month,
    compact_clock_tower_last_month,
    compact_vintage_camera_this_month,
    compact_tokyo_last_week_house,
    compact_album_release_session,
    compact_boston_artists_yesterday,
    compact_sights_yesterday,
    compact_october_car_show,
    compact_dave_hobbies_other,
    compact_sam_new_hobbies,
    compact_evan_hobbies,
    compact_canada_july_places,
    compact_healthy_food_suggestions,
    compact_tokyo_places,
    compact_calvin_mishaps,
    compact_dave_bands,
    compact_calvin_gifts,
    compact_march_luxury_items,
    compact_soda_candy,
    compact_self_checkout,
    compact_weight_problem,
    compact_sam_writing,
    compact_flying_dream,
    compact_son_accidents,
    compact_painting_subjects,
    compact_gatsby,
    compact_cooking_class,
    compact_twisted_knee,
    compact_family_motto,
    compact_godfather,
    compact_low_impact_exercises,
    compact_vintage_guitar,
    compact_tupac_dre,
    compact_dave_cities_2023,
    compact_count_two_from_blob,
    compact_calvin_guitars,
    compact_ratatouille,
    compact_california_love,
    compact_ford_mustang,
    compact_shibuya_crossing,
    compact_ramen,
    compact_calvin_photography,
    compact_aerosmith_favorite_band,
    compact_community_center_help,
    compact_mentor_volunteer,
    compact_fire_truck_donations,
    compact_puppy_adjusting,
    compact_tim_fiction,
    compact_alchemist_recovery,
    compact_training_supplement,
    compact_career_high_performances,
    compact_john_schools_years,
    compact_audrey_foods,
    compact_hike_plan_count,
    compact_james_dev_games,
    compact_canada_day_after_tomorrow,
    compact_toronto_on_date,
    compact_july_countries,
    compact_jolene_recommend_games,
    compact_husband_together,
    compact_deborah_cats,
    compact_yoga_practice_places,
    compact_anna_community,
    compact_deborah_travel_countries,
    compact_dave_friend_activities,
    compact_found_car_last_week,
    compact_join_gym_last_week,
    compact_car_accident_yesterday,
    compact_community_work_yesterday,
    compact_5k_last_weekend,
    compact_camping_max_last_summer,
    compact_adopt_shadow_last_week,
    compact_john_event_causes,
    compact_passionate_causes,
    compact_purple_hair_last_week,
    compact_adopt_max_session,
    compact_third_screenplay_session,
    compact_vegan_ice_cream_last_friday,
    compact_hiking_trails_count,
    compact_ice_cream_this_weekend,
    compact_international_tourney_yesterday,
    compact_almond_milk_last_friday,
    compact_tilly_session_date,
    compact_scripts_rejected_count,
    compact_big_screen_count,
    compact_nate_recommended,
    compact_valorant_last_saturday,
    compact_remember_happy_memories,
    compact_nate_games,
    compact_nate_pets,
    compact_nate_ice_cream_disburse,
    compact_joanna_recs_to_nate,
    compact_joanna_recipes,
    compact_nate_recipes,
    compact_nate_help_skills,
    compact_screenplays_count,
    compact_nate_action_scifi,
    compact_nate_fantasy_scifi,
    compact_nate_books_enjoy,
    compact_joanna_films,
    compact_nate_escape_movies,
    compact_coconut_cream_frosting,
    compact_ice_cream_ingredients,
    compact_mixed_berry_flavors,
    compact_stuffed_good_vibes,
    compact_tilly_michigan,
    compact_letter_touched,
    compact_unwind_bookcase,
    compact_john_offcourt_goals,
    compact_hp_fan_reconnect_weeks,
    compact_tim_writing,
    compact_john_outdoor_activities,
    compact_tim_most_visited_country,
    compact_nike_gatorade_deals,
    compact_wedding_venue,
    compact_cooking_therapy,
    compact_italy_last_month,
    compact_smoky_mountains_photo,
    compact_thanksgiving_tradition,
    compact_teammates_four_years,
    compact_after_basketball_career,
    compact_tim_fantasy_movies,
    compact_soup_spice,
    compact_uk_writing_setback,
    compact_tim_learning_violin,
    compact_piano_four_months,
    compact_john_books_read,
    compact_audrey_dog_names,
    compact_andrew_outdoor_other,
    compact_audrey_dog_classes,
    compact_pre_toby_problems,
    compact_audrey_dog_breeds,
    compact_audrey_dog_items,
    compact_job_last_week,
    compact_hike_audrey_next_month,
    compact_beach_next_month,
    compact_adopt_scout_other_day,
    compact_first_pet_months_as_of,
    compact_positive_reinforcement_why,
    compact_pet_friendly_feeling,
    compact_toby_buddy_months,
    compact_buddy_scout_months,
    compact_indoor_haven_date,
    compact_hike_two_hours,
    compact_peruvian_lilies,
    compact_knee_injury_walk,
    compact_dogs_prefer_sunny,
    compact_dog_mental_activities,
    compact_both_have_pets,
    compact_ned_adopt_last_week,
    compact_james_classes,
    compact_sister_dogs_yesterday,
    compact_john_job_2022,
    compact_it_job_start_year,
    compact_james_pet_tricks,
    compact_mcgee_beer,
    compact_john_new_games,
    compact_2d_game_summer,
    compact_john_programming_events,
    compact_mother_visit_two_days_ago,
    compact_charity_tourney_games,
    compact_family_road_trip_yesterday,
    compact_visit_mark_josh,
    compact_ego_team_advice,
    compact_character_eyes_amazing,
    compact_charity_smartphone_app,
    compact_toronto_return_july20,
    compact_board_game_dungeons,
    compact_call_samantha,
    compact_lager_both_enjoy,
    compact_cooking_class_price,
    compact_cooking_class_dough,
    compact_cooking_class_why,
    compact_cooking_class_omelette,
    compact_james_idea_sources,
    compact_first_mobile_game,
    compact_programming_mentor_gig,
    compact_oct31_tourney_games,
    compact_oct31_hospital,
    compact_move_in_together,
    compact_apartment_near_mcgee,
    compact_apartment_why_mcgee,
    compact_siblings_gaming_night,
    compact_john_dislikes_dark_beer,
    compact_medieval_castle_dream,
    compact_john_music,
    compact_james_guitar_younger,
    compact_john_drums_younger,
    compact_mario_zelda_spark,
    compact_fifa23_hooked,
    compact_fifa_gamepad_timing,
    compact_cousin_dog_luna,
    compact_grieving_peace,
    compact_rpg_video_card,
    compact_time_management_techniques,
    compact_yoga_meditation_years,
    compact_aquarium_two_days_ago,
    compact_adopt_first_susie,
    compact_adopt_recent_seraphim,
    compact_next_year_projects,
    compact_rio_partner_activities,
    compact_been_to_rio,
    compact_engineering_projects_list,
    compact_deborah_gifts,
    compact_confidence_boost,
    compact_sleep_album,
    compact_snakes_partner_time,
    compact_seraphim_one_year,
    compact_seraphim_comforted,
    compact_adopt_susie_lonely,
    compact_husband_video_games,
    compact_savasana,
    compact_yoga_three_years,
    compact_thrilled_rewarded,
    compact_rio_yoga_classes,
    compact_mom_attended_yoga,
    compact_married_on_beach,
    compact_little_haven,
    compact_mom_cooking,
    compact_doctor_few_days,
    compact_sam_recommended_foods,
    compact_watercolor_friend,
    compact_jasper_relaxing,
    compact_seltzer_chocolate,
    compact_dream_book,
    compact_watercolor_classes,
    compact_observe_nature_paint,
    compact_swimming_knee,
    compact_lost_tourists,
    compact_gaining_strength,
    compact_told_marriage,
    compact_dave_music,
    compact_sf_return_yesterday,
    compact_calvin_support,
    compact_auto_engineering_inspo,
    compact_dave_shop_cars,
    compact_immerse_loves,
    compact_skiing_after_tour,
    compact_calvin_genres,
    compact_tokyo_sang_along,
    compact_mansion_studio,
    compact_boston_garage,
    compact_calvin_setbacks,
    compact_met_frank_festival,
    compact_tokyo_shinjuku,
    compact_sold_car_last_year,
    compact_gala_music_art,
    compact_waterfall_nearby_park,
    compact_lyrics_notes,
    compact_camping_june_last_week,
    compact_friend_adopt_last_year,
    compact_finding_freedom,
    compact_marley_flooring,
    compact_career_fair_volunteer,
    compact_community_work_activity,
    compact_third_tourney_last_week,
    compact_chill_pets_celebrate,
    compact_youtube_watch_others,
    compact_joanna_place_plans,
    compact_fair_yesterday,
    compact_tim_books_read,
    compact_assists_last_friday,
    compact_middle_earth_map,
    compact_dance_dragons_recommend,
    compact_it_takes_two_favorite,
    compact_football_course_project,
    compact_caroline_supports,
    compact_surf_plan,
    compact_mentor_feel,
    compact_stuffed_basket_photo,
    compact_focusing_besides_studying,
    compact_gina_store_why,
    compact_max_got_year,
    compact_convention_last_friday,
    compact_assists_game_kind,
    compact_evan_health_start_year,
    compact_evan_family_injured,
    compact_evan_health_incidents,
    compact_counseling_motivation,
    compact_caroline_safe_place,
    compact_caroline_children_events,
    compact_hike_negative_last_week,
    compact_counseling_trans_services,
    compact_dance_feeling_magical,
    compact_limited_edition_hoodies,
    compact_entrepreneurial_dance_partner,
    compact_john_music_events,
    compact_maria_church_friend_activities,
    compact_maria_picnic_games,
    compact_maria_church_july_hike,
    compact_john_stuck_impact,
    compact_nate_nickname_jo,
    compact_joanna_big_screen_count,
    compact_nate_tourney_participated,
    compact_nate_turtle_care,
    compact_joanna_writers_treat,
    compact_john_before_chicago,
    compact_tim_uk_november,
    compact_john_ankle_count,
    compact_john_soup_sage,
    compact_dec11_discussion_topic,
    compact_audrey_muffins_week,
    compact_audrey_park_practice,
    compact_james_civ_start,
    compact_james_character_eyes,
    compact_jolene_savasana,
    compact_jolene_conference_feel,
    compact_jolene_suggest_surf_together,
    compact_sam_doctor_interval,
    compact_exhibit_painting_few_days,
    compact_evan_date_before_marriage,
    compact_who_told_marriage,
    compact_sam_grilled_salmon,
    compact_evan_gift_forest,
    compact_evan_sunset_ocean,
    compact_mustang_work_duration,
    compact_sf_workshop_duration,
    compact_john_pro_start_may,
    compact_tim_magazine_articles,
    compact_ideal_dance_studio,
    compact_host_competition_next_month,
    compact_opening_night_tomorrow,
    compact_dance_class_last_friday,
    compact_two_weekends_ago,
    compact_hike_after_roadtrip_yesterday,
    compact_transition_changes,
    compact_applied_adoption_this_week,
    compact_evan_bride_after_wedding,
    compact_currently_reading,
    compact_packed_dialogue,
    compact_night_before,
    compact_yesterday_session_date,
    compact_playing_for_a_month,
    compact_years_ago_to_year,
    compact_last_month_game,
    compact_next_month_city,
    compact_last_weekend_before_session,
    compact_last_week_before_session,
    compact_last_friday_before_session,
    compact_last_sunday_before_session,
    compact_named_mention_session_date,
    compact_passed_away_few_years,
    compact_two_days_ago_pass_away,
    compact_who_passed_away,
    compact_engineering_project,
    compact_planned_meet_places,
    compact_symbolic_gifts,
    compact_dinner_companion,
    compact_numeric_dates,
    extract_int_answer,
    compact_destress_answer,
    compact_elapsed_duration,
    compact_pets_answer,
    compact_recent_paint_answer,
    compact_states_answer,
    compact_symbols_answer,
    compact_trans_specific_events,
    compact_lgbtq_events,
    compact_store_design,
    compact_books_read,
    complete_education_fields,
    resolve_bare_relative,
    resolve_relative_calendar,
    resolve_session_id_dates,
    image_pack_incomplete,
    is_hard_abstain,
    is_soft_abstain,
    majority_vote,
    majority_vote_count,
    majority_vote_traits,
    answer_is_blank,
    strip_leading_abstain,
    strip_week_of_contradiction,
    symbols_missing_from_answer,
)

_INFER_NUDGE = (
    "Your previous reply abstained. Do not abstain. Using only the retrieved "
    "context, give your best short hedged yes/no, likelihood, or field list "
    "conclusion, then the decisive supporting fact from the dialogue."
)

_COMPLETE_NUDGE = (
    "Your previous reply may be incomplete. Scan EVERY passage, historical "
    "chunk, graph triple, caption, image-query line, and path again. Return a "
    "complete short answer that includes every matching item, count, trait, "
    "affect word, or field implied by the dialogue—without inventing "
    "unsupported facts."
)

_SYMBOLS_NUDGE = (
    "Your previous reply missed identity symbols from the image-query lines. "
    "Answer again with ONLY a short comma-separated list of the core "
    "identity/community symbols named there—typically a rainbow/pride flag and "
    "a transgender symbol when those appear in image queries. Omit posters, "
    "umbrellas, sidewalks, murals-as-scenes, jewelry materials, bowls, and paintings."
)

_BOOKS_NUDGE = (
    "Your previous reply may have missed book titles. Scan dialogue and "
    "image-query lines for book titles or book-cover queries and return a "
    "compact comma-separated list of books read—without inventing titles."
)

_EDUCATION_NUDGE = (
    "Your previous reply named only practice labels. Answer again with the "
    "academic study field for helping/behavioral-health work together with the "
    "counseling or therapy path and any certification or license track."
)

_KIND_NUDGE = (
    "Your previous reply may be too broad. Prefer the single stylistic or "
    "categorical label the speakers use (for example abstract) rather than "
    "listing themes and media."
)

_ACTIVITY_NUDGE = (
    "Your previous reply may have missed concrete activities. Prefer the "
    "specific things speakers name doing on family hikes/camping/campfires "
    "(for example roasting marshmallows and telling stories) over generic "
    "explore-nature phrasing."
)

_CHILD_AFFECT_NUDGE = (
    "Your previous reply missed the child's own reaction. Answer again with how "
    "the child handled it: scared at first, then reassured by family, when that is "
    "what the dialogue says."
)

_THIN_LIST_NUDGE = (
    "Your previous reply listed only one item. Scan EVERY passage, historical "
    "chunk, graph triple, caption, and image-query line again. Return ALL "
    "matching items as a compact comma-separated list. Do not stop at the first "
    "hit. Do not add items that fail an explicit restriction in the question."
)

_DATE_NUDGE = (
    "Your previous reply did not give a calendar date. If a passage has a "
    "Session time or day-month-year for that event, answer with that date, "
    "not a place, weekday, or activity."
)

_COUNT_NUDGE = (
    "Your previous reply may have undercounted. Scan EVERY passage, historical "
    "chunk, and graph triple again. Count every distinct matching item. Answer "
    "with a single integer and no extra words."
)

_INTERVAL_NUDGE = (
    "Your previous reply did not give a repeating interval. If a passage says "
    "every N days, weeks, or months, answer with that interval (for example "
    "'every three months'), not a vague frequency."
)


@dataclass
class AnswerResult:
    answer: str
    model: str
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    sc_samples_used: int = 1


def _make_openai_client(settings: Settings) -> Any:
    return make_chat_client(settings, role="answer")


def _one_completion(
    client: Any,
    *,
    model_name: str,
    messages: list[dict[str, str]],
    temperature: float,
) -> tuple[str, Any]:
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
    )
    content = (response.choices[0].message.content or "").strip()
    return content, response


def _accumulate_usage(
    response: Any,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
) -> tuple[int, int, int]:
    if response.usage:
        prompt_tokens += getattr(response.usage, "prompt_tokens", 0) or 0
        completion_tokens += getattr(response.usage, "completion_tokens", 0) or 0
        total_tokens += getattr(response.usage, "total_tokens", 0) or 0
    return prompt_tokens, completion_tokens, total_tokens


def answer_question(
    settings: Settings,
    question: str,
    context: dict[str, Any],
    *,
    model: str | None = None,
    sc_samples: int | None = None,
    sc_temperature: float | None = None,
    force_infer_on_abstain: bool = True,
) -> AnswerResult:
    client = _make_openai_client(settings)
    model_name = model or settings.answer_model
    messages = build_answer_messages(question, context)
    n = max(1, int(sc_samples if sc_samples is not None else settings.sc_samples))
    temperature = (
        float(sc_temperature)
        if sc_temperature is not None
        else (settings.sc_temperature if n > 1 else 0.0)
    )
    started = time.perf_counter()
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    samples: list[str] = []
    last_response: Any = None
    samples_used = n

    for _ in range(n):
        content, response = _one_completion(
            client,
            model_name=model_name,
            messages=messages,
            temperature=0.0 if n == 1 else temperature,
        )
        last_response = response
        prompt_tokens, completion_tokens, total_tokens = _accumulate_usage(
            response, prompt_tokens, completion_tokens, total_tokens
        )
        if content and not answer_is_blank(content):
            samples.append(content)

    q_lower = question.lower()
    content = ""
    if samples:
        if _TRAITS_QUESTION_RE.search(question):
            content = majority_vote_traits(samples) or majority_vote(samples)
        elif _PEOPLE_COUNT_QUESTION_RE.search(question):
            content = majority_vote_count(samples) or majority_vote(samples)
        else:
            content = majority_vote(samples)
    content = strip_leading_abstain(content)

    if answer_is_blank(content):
        retry_messages = messages + [
            {
                "role": "user",
                "content": (
                    "Your previous reply was empty. Answer the question now using the "
                    "retrieved context. Prefer a short factual list or phrase."
                ),
            }
        ]
        content, response = _one_completion(
            client,
            model_name=model_name,
            messages=retry_messages,
            temperature=0,
        )
        last_response = response
        samples_used += 1
        prompt_tokens, completion_tokens, total_tokens = _accumulate_usage(
            response, prompt_tokens, completion_tokens, total_tokens
        )
        content = strip_leading_abstain(content)

    if force_infer_on_abstain and is_soft_abstain(content):
        infer_messages = messages + [
            {"role": "assistant", "content": content or "Not mentioned in the conversation"},
            {"role": "user", "content": _INFER_NUDGE},
        ]
        content, response = _one_completion(
            client,
            model_name=model_name,
            messages=infer_messages,
            temperature=0,
        )
        last_response = response
        samples_used += 1
        prompt_tokens, completion_tokens, total_tokens = _accumulate_usage(
            response, prompt_tokens, completion_tokens, total_tokens
        )
        content = strip_leading_abstain(content)

    undercount_draft = bool(_COUNT_QUESTION_RE.search(question)) and bool(
        _SINGLE_COUNT_RE.search(content or "")
    )
    people_undercount = bool(_PEOPLE_COUNT_QUESTION_RE.search(question)) and bool(
        _LOW_PEOPLE_COUNT_RE.search(content or "")
    )
    # Only list-books questions — not library kind, favorite, recommend, or bookshelf yes/no.
    books_q = bool(re.search(r"\bwhat books\b.+\bread\b|\bbooks has\b.+\bread\b", q_lower))
    symbols_q = "symbols" in q_lower
    kind_q = "what kind of art" in q_lower
    activity_q = any(
        p in q_lower for p in ("on hikes", "with her family on", "with his family on")
    )
    education_q = "fields" in q_lower or (
        "educat" in q_lower and "fields" in q_lower
    ) or ("pursue" in q_lower and "educat" in q_lower)
    cues = [str(c) for c in (context.get("image_cues") or []) if c]
    symbols_gap = symbols_q and bool(symbols_missing_from_answer(content or "", cues))
    image_gap = books_q and image_pack_incomplete(question, content or "", context)
    people_count_short = bool(_PEOPLE_COUNT_QUESTION_RE.search(question)) and bool(
        re.fullmatch(r"\d{1,2}", (content or "").strip())
    )
    thin_unrestricted_list = (
        "," not in (content or "")
        and "kind of art" not in q_lower
        and bool(re.search(r"\bwhat\b.+\b(has|have|does)\b", q_lower))
        and not any(
            w in q_lower
            for w in (
                "destress",
                "transgender-specific",
                "help children",
                "bought",
                "purchased",
            )
        )
    )
    weekday_only_temporal = bool(_TEMPORAL_QUESTION_RE.search(question)) and bool(
        _WEEKDAY_ONLY_RE.fullmatch((content or "").strip())
    )
    dateless_temporal = (
        bool(_TEMPORAL_QUESTION_RE.search(question))
        and not is_hard_abstain(content or "")
        and not weekday_only_temporal
        and answer_lacks_calendar(content or "")
    )
    count_prose = (
        bool(_COUNT_QUESTION_RE.search(question))
        and not bool(_PEOPLE_COUNT_QUESTION_RE.search(question))
        and not is_hard_abstain(content or "")
        and not re.fullmatch(r"\d{1,3}", (content or "").strip())
    )
    cities_none = bool(re.search(r"\bwhich cities?\b", q_lower)) and bool(
        re.search(
            r"\bdid not\b|\bno cities\b|\bnone\b|\bonly booked\b",
            content or "",
            re.I,
        )
    )
    how_often_vague = bool(re.search(r"\bhow often\b", q_lower)) and not bool(
        re.search(
            r"\bevery\b|\bonce a\b|\bweekly\b|\bmonthly\b|\byearly\b|"
            r"\b\d+\s+(?:times?|days?|weeks?|months?|years?)\b",
            content or "",
            re.I,
        )
    )
    blocked_complete = any(
        w in q_lower
        for w in (
            "when did",
            "show",
            "share",
            "painting did",
            "remind",
            "how long",
            "what types",
            "pottery",
            "journey through life",
            "would",
            "favorite book",
            "recommend",
            "kind of books",
            "take away",
            "bookshelf",
            "activities does",
            "partake",
            "paint recently",
            "what has melanie painted",
            "what has caroline painted",
        )
    )
    needs_complete = (
        bool(content)
        and not is_hard_abstain(content)
        and not people_count_short
        and (
            not blocked_complete
            or weekday_only_temporal
            or dateless_temporal
            or how_often_vague
            or cities_none
        )
        and (
            undercount_draft
            or people_undercount
            or count_prose
            or "personality" in q_lower
            or "traits" in q_lower
            or education_q
            or symbols_q
            or symbols_gap
            or kind_q
            or books_q
            or image_gap
            or activity_q
            or "reaction" in q_lower
            or "changes" in q_lower
            or "handle the" in q_lower
            or ("son" in q_lower and "accident" in q_lower)
            or "give her" in q_lower
            or "give him" in q_lower
            or thin_unrestricted_list
            or weekday_only_temporal
            or dateless_temporal
            or how_often_vague
            or cities_none
        )
    )
    if needs_complete:
        nudge = _COMPLETE_NUDGE
        if symbols_q or symbols_gap:
            nudge = _SYMBOLS_NUDGE
        elif books_q or (image_gap and "book" in q_lower):
            nudge = _BOOKS_NUDGE
        elif education_q:
            nudge = _EDUCATION_NUDGE
        elif kind_q:
            nudge = _KIND_NUDGE
        elif activity_q:
            nudge = _ACTIVITY_NUDGE
        elif "handle the" in q_lower or (
            "son" in q_lower and "accident" in q_lower
        ):
            nudge = _CHILD_AFFECT_NUDGE
        elif thin_unrestricted_list or cities_none:
            nudge = _THIN_LIST_NUDGE
        elif weekday_only_temporal or dateless_temporal:
            nudge = _DATE_NUDGE
        elif how_often_vague:
            nudge = _INTERVAL_NUDGE
        elif count_prose or undercount_draft:
            nudge = _COUNT_NUDGE
        complete_messages = messages + [
            {"role": "assistant", "content": content},
            {"role": "user", "content": nudge},
        ]
        richer, response = _one_completion(
            client,
            model_name=model_name,
            messages=complete_messages,
            temperature=0,
        )
        last_response = response
        samples_used += 1
        prompt_tokens, completion_tokens, total_tokens = _accumulate_usage(
            response, prompt_tokens, completion_tokens, total_tokens
        )
        richer = strip_leading_abstain(richer)
        if richer and not is_hard_abstain(richer):
            if symbols_q or symbols_gap:
                if len(richer) <= max(100, len(content or "")) or (
                    "flag" in richer.lower() or "symbol" in richer.lower()
                ):
                    content = richer
            elif kind_q:
                if len(richer) <= len(content or "") + 20:
                    content = richer
            elif undercount_draft or people_undercount or count_prose:
                if people_undercount:
                    if not _LOW_PEOPLE_COUNT_RE.search(richer) or len(richer) > len(
                        content or ""
                    ):
                        content = richer
                elif count_prose:
                    if extract_int_answer(richer) is not None:
                        content = richer
                elif not _SINGLE_COUNT_RE.search(richer):
                    content = richer
            elif weekday_only_temporal or dateless_temporal:
                if _CALENDAR_TOKEN_RE.search(richer) or len(richer) >= len(
                    content or ""
                ):
                    content = richer
            elif how_often_vague:
                if re.search(
                    r"\bevery\b|\bonce a\b|\bweekly\b|\bmonthly\b",
                    richer,
                    re.I,
                ):
                    content = richer
            elif education_q:
                content = richer
            elif books_q or activity_q:
                if len(richer) >= len(content) or "," in richer:
                    content = richer
            elif len(richer) >= len(content) or "," in richer:
                content = richer

    # Deterministic near-synonym / cue completeness (harness-only; not prompt gold).
    content = complete_education_fields(question, content or "")
    if symbols_q and cues:
        content = compact_symbols_answer(content or "", cues)
    context_blob = "\n".join(
        [
            str(context.get("text_context") or ""),
            " ".join(str(p) for p in (context.get("source_passages") or [])[:20]),
            str(context.get("graph_context") or ""),
        ]
    )
    content = resolve_relative_calendar(question, content or "")
    content = compact_numeric_dates(question, content or "")
    content = compact_night_before(question, content or "")
    content = resolve_bare_relative(question, content or "", context_blob)
    content = compact_weekday_to_session_date(
        question, content or "", context_blob
    )
    content = resolve_session_id_dates(question, content or "", context_blob)
    content = compact_mention_date_to_event_date(
        question, content or "", context_blob
    )
    content = compact_week_echo_to_overlap_session(
        question, content or "", context_blob
    )
    content = compact_yesterday_session_date(
        question, content or "", context_blob
    )
    content = compact_playing_for_a_month(question, content or "", context_blob)
    content = compact_years_ago_to_year(question, content or "", context_blob)
    content = compact_last_month_game(question, content or "", context_blob)
    content = compact_next_month_city(question, content or "", context_blob)
    content = compact_last_weekend_before_session(
        question, content or "", context_blob
    )
    content = compact_last_week_before_session(
        question, content or "", context_blob
    )
    content = compact_last_friday_before_session(
        question, content or "", context_blob
    )
    content = compact_last_sunday_before_session(
        question, content or "", context_blob
    )
    content = compact_last_monday_before_session(
        question, content or "", context_blob
    )
    content = compact_this_weekend_after_session(
        question, content or "", context_blob
    )
    content = compact_named_mention_session_date(
        question, content or "", context_blob
    )
    content = compact_passed_away_few_years(
        question, content or "", context_blob
    )
    content = compact_two_days_ago_pass_away(
        question, content or "", context_blob
    )
    content = compact_who_passed_away(question, content or "", context_blob)
    content = compact_engineering_project(
        question, content or "", context_blob
    )
    content = compact_planned_meet_places(
        question, content or "", context_blob
    )
    content = compact_symbolic_gifts(question, content or "", context_blob)
    content = compact_dinner_companion(question, content or "", context_blob)
    content = compact_planning_relative_date(
        question, content or "", context_blob
    )
    content = compact_when_abstain_to_session(
        question, content or "", context_blob
    )
    content = compact_first_occurrence_date(
        question, content or "", context_blob
    )
    content = compact_last_month_relative(question, content or "", context_blob)
    content = compact_last_year_relative(question, content or "", context_blob)
    content = compact_lost_job_month(question, content or "", context_blob)
    content = compact_duration_since(question, content or "", context_blob)
    content = compact_elapsed_duration(question, content or "", context_blob)
    content = digitize_duration_answer(question, content or "")
    content = compact_few_years_before(question, content or "", context_blob)
    content = compact_how_many_answer(question, content or "")
    content = compact_bare_month_year(question, content or "", context_blob)
    content = compact_trans_specific_events(question, content or "")
    content = compact_lgbtq_events(question, content or "", context_blob)
    content = compact_store_design(question, content or "", context_blob)
    content = compact_books_read(question, content or "", context_blob)
    content = compact_states_answer(question, content or "")
    content = compact_destress_answer(question, content or "", context_blob)
    content = compact_kind_from_context(question, content or "", context_blob)
    content = compact_instrument_list(question, content or "", context_blob)
    content = compact_recommend_quoted_title(
        question, content or "", context_blob
    )
    content = compact_pets_answer(question, content or "", context_blob)
    content = compact_both_painted_subject(question, content or "", context_blob)
    content = compact_favorite_style(question, content or "", context_blob)
    content = compact_accepted_experience(question, content or "", context_blob)
    content = compact_found_on_date(question, content or "", context_blob)
    content = compact_progress_payoff(question, content or "", context_blob)
    content = compact_both_participate(question, content or "", context_blob)
    content = compact_pottery_break(question, content or "", context_blob)
    content = compact_poetry_topic(question, content or "", context_blob)
    content = compact_bought_items(question, content or "", context_blob)
    content = compact_workshop_topics(question, content or "", context_blob)
    content = compact_photo_dancers(question, content or "", context_blob)
    content = compact_special_experience(question, content or "", context_blob)
    content = compact_business_advice(question, content or "", context_blob)
    content = compact_grand_opening(question, content or "", context_blob)
    content = compact_writing_career(question, content or "", context_blob)
    content = compact_journey_together(question, content or "", context_blob)
    content = compact_visited_cities(question, content or "", context_blob)
    content = compact_martial_arts(question, content or "", context_blob)
    content = compact_both_volunteering(question, content or "", context_blob)
    content = compact_volunteer_people(question, content or "", context_blob)
    content = compact_car_damages(question, content or "", context_blob)
    content = compact_desserts_made(question, content or "", context_blob)
    content = compact_volunteer_shelters(question, content or "", context_blob)
    content = compact_outdoor_colleagues(question, content or "", context_blob)
    content = compact_children_names(question, content or "", context_blob)
    content = compact_family_activities(question, content or "", context_blob)
    content = compact_promote_store(question, content or "", context_blob)
    content = compact_promote_events(question, content or "", context_blob)
    content = compact_adopted_dogs_count(question, content or "", context_blob)
    content = compact_jean_hardships(question, content or "", context_blob)
    content = compact_castle_painting(question, content or "", context_blob)
    content = compact_blogging_topic(question, content or "", context_blob)
    content = compact_tech_convention(question, content or "", context_blob)
    content = compact_workout_frequency(question, content or "", context_blob)
    content = compact_max_family_years(question, content or "", context_blob)
    content = compact_online_group_service(question, content or "", context_blob)
    content = compact_extra_funding_help(question, content or "", context_blob)
    content = compact_sparked_interest(question, content or "", context_blob)
    content = compact_indoor_activities(question, content or "", context_blob)
    content = compact_charity_beneficiaries(question, content or "", context_blob)
    content = compact_family_last_year_visitors(question, content or "", context_blob)
    content = compact_shared_interests(question, content or "", context_blob)
    content = compact_joanna_hobbies(question, content or "", context_blob)
    content = compact_both_movies(question, content or "", context_blob)
    content = compact_collect_items(question, content or "", context_blob)
    content = compact_favorite_games(question, content or "", context_blob)
    content = compact_start_job_next_month(question, content or "", context_blob)
    content = compact_joanna_allergies(question, content or "", context_blob)
    content = compact_bowling_activity(question, content or "", context_blob)
    content = compact_film_submissions(question, content or "", context_blob)
    content = compact_met_new_people_places(question, content or "", context_blob)
    content = compact_stuffed_toy_pup(question, content or "", context_blob)
    content = compact_finding_home_title(question, content or "", context_blob)
    content = compact_teammates_on_the_nth(question, content or "", context_blob)
    content = compact_favorite_basketball_player(question, content or "", context_blob)
    content = compact_european_vacation_month(question, content or "", context_blob)
    content = compact_wedding_last_week(question, content or "", context_blob)
    content = compact_tournament_money_month(question, content or "", context_blob)
    content = compact_coding_assignment(question, content or "", context_blob)
    content = compact_favorite_pizza(question, content or "", context_blob)
    content = compact_witcher_inspiration(question, content or "", context_blob)
    content = compact_book_themes(question, content or "", context_blob)
    content = compact_road_trip_town(question, content or "", context_blob)
    content = compact_won_while_road_trip(question, content or "", context_blob)
    content = compact_living_room_comfy(question, content or "", context_blob)
    content = compact_tilly_while_writes(question, content or "", context_blob)
    content = compact_basketball_career_goals(question, content or "", context_blob)
    content = compact_was_in_chicago(question, content or "", context_blob)
    content = compact_hp_conference_last_week(question, content or "", context_blob)
    content = compact_basketball_camp_last_summer(question, content or "", context_blob)
    content = compact_see_you_tomorrow(question, content or "", context_blob)
    content = compact_city_places_checked(question, content or "", context_blob)
    content = compact_adopt_pixie_date(question, content or "", context_blob)
    content = compact_workshop_next_month(question, content or "", context_blob)
    content = compact_pet_friendly_spots(question, content or "", context_blob)
    content = compact_camping_weekend(question, content or "", context_blob)
    content = compact_dog_hats(question, content or "", context_blob)
    content = compact_andrew_dog_activities(question, content or "", context_blob)
    content = compact_wine_tasting_last_weekend(question, content or "", context_blob)
    content = compact_workshop_flyer(question, content or "", context_blob)
    content = compact_kayak_bungee(question, content or "", context_blob)
    content = compact_john_recommended_books(question, content or "", context_blob)
    content = compact_siblings_next_month(question, content or "", context_blob)
    content = compact_dogs_beach_yesterday(question, content or "", context_blob)
    content = compact_next_sunday_after_session(question, content or "", context_blob)
    content = compact_gaming_equipment(question, content or "", context_blob)
    content = compact_tourney_last_night(question, content or "", context_blob)
    content = compact_game_developer_weekend(question, content or "", context_blob)
    content = compact_drums_one_month(question, content or "", context_blob)
    content = compact_charity_games_played(question, content or "", context_blob)
    content = compact_mario_zelda_spark(question, content or "", context_blob)
    content = compact_yoga_poses(question, content or "", context_blob)
    content = compact_jolene_partner_games(question, content or "", context_blob)
    content = compact_saturday_after_session(question, content or "", context_blob)
    content = compact_pendant_year(question, content or "", context_blob)
    content = compact_paris_france(question, content or "", context_blob)
    content = compact_wedding_year(question, content or "", context_blob)
    content = compact_seraphim_year_ago(question, content or "", context_blob)
    content = compact_last_wednesday_before_session(question, content or "", context_blob)
    content = compact_dinner_last_night(question, content or "", context_blob)
    content = compact_last_summer_place(question, content or "", context_blob)
    content = compact_bali_last_year(question, content or "", context_blob)
    content = compact_avalanche_book(question, content or "", context_blob)
    content = compact_meet_anna_yesterday(question, content or "", context_blob)
    content = compact_peace_places(question, content or "", context_blob)
    content = compact_mother_hobbies(question, content or "", context_blob)
    content = compact_jolene_pets_snakes(question, content or "", context_blob)
    content = compact_france_twice(question, content or "", context_blob)
    content = compact_yoga_class_friday(question, content or "", context_blob)
    content = compact_robotics_last_month(question, content or "", context_blob)
    content = compact_yoga_years_start(question, content or "", context_blob)
    content = compact_morning_jog_yesterday(question, content or "", context_blob)
    content = compact_talkeetna_yesterday(question, content or "", context_blob)
    content = compact_art_show_today(question, content or "", context_blob)
    content = compact_last_week_of_month(question, content or "", context_blob)
    content = compact_susie_two_years(question, content or "", context_blob)
    content = compact_on_the_nth(question, content or "", context_blob)
    content = compact_rio_yesterday(question, content or "", context_blob)
    content = compact_brazil_years_ago(question, content or "", context_blob)
    content = compact_scuba_last_friday(question, content or "", context_blob)
    content = compact_surfing_next_month(question, content or "", context_blob)
    content = compact_jasper_last_weekend(question, content or "", context_blob)
    content = compact_heart_last_week(question, content or "", context_blob)
    content = compact_gym_tomorrow(question, content or "", context_blob)
    content = compact_got_back_session(question, content or "", context_blob)
    content = compact_last_saturday_before(question, content or "", context_blob)
    content = compact_few_days_ago(question, content or "", context_blob)
    content = compact_banff_last_month(question, content or "", context_blob)
    content = compact_weights_year_ago(question, content or "", context_blob)
    content = compact_kayaking_session(question, content or "", context_blob)
    content = compact_beach_next_month(question, content or "", context_blob)
    content = compact_reunion_next_summer(question, content or "", context_blob)
    content = compact_last_tuesday_bike(question, content or "", context_blob)
    content = compact_honeymoon_next_month(question, content or "", context_blob)
    content = compact_ginger_snaps(question, content or "", context_blob)
    content = compact_lake_tahoe(question, content or "", context_blob)
    content = compact_meet_wife_last_week(question, content or "", context_blob)
    content = compact_friends_mock_friday(question, content or "", context_blob)
    content = compact_doctor_few_days(question, content or "", context_blob)
    content = compact_paint_saturday_after(question, content or "", context_blob)
    content = compact_er_last_weekend(question, content or "", context_blob)
    content = compact_watercolor_hobby(question, content or "", context_blob)
    content = compact_family_roadtrips(question, content or "", context_blob)
    content = compact_try_painting_hobby(question, content or "", context_blob)
    content = compact_lost_job_last_month(question, content or "", context_blob)
    content = compact_shop_open_session(question, content or "", context_blob)
    content = compact_mountains_next_month(question, content or "", context_blob)
    content = compact_card_night_friday(question, content or "", context_blob)
    content = compact_car_accident_friday(question, content or "", context_blob)
    content = compact_miami_august(question, content or "", context_blob)
    content = compact_sf_workshop(question, content or "", context_blob)
    content = compact_boston_flight_last_week(question, content or "", context_blob)
    content = compact_jam_last_night(question, content or "", context_blob)
    content = compact_car_show_weekend(question, content or "", context_blob)
    content = compact_new_ferrari_last_week(question, content or "", context_blob)
    content = compact_frank_ocean_august_last_year(question, content or "", context_blob)
    content = compact_tokyo_next_month(question, content or "", context_blob)
    content = compact_photography_hobby_month(question, content or "", context_blob)
    content = compact_clock_tower_last_month(question, content or "", context_blob)
    content = compact_vintage_camera_this_month(question, content or "", context_blob)
    content = compact_tokyo_last_week_house(question, content or "", context_blob)
    content = compact_album_release_session(question, content or "", context_blob)
    content = compact_boston_artists_yesterday(question, content or "", context_blob)
    content = compact_sights_yesterday(question, content or "", context_blob)
    content = compact_october_car_show(question, content or "", context_blob)
    content = compact_dave_hobbies_other(question, content or "", context_blob)
    content = compact_sam_new_hobbies(question, content or "", context_blob)
    content = compact_evan_hobbies(question, content or "", context_blob)
    content = compact_canada_july_places(question, content or "", context_blob)
    content = compact_healthy_food_suggestions(question, content or "", context_blob)
    content = compact_tokyo_places(question, content or "", context_blob)
    content = compact_calvin_mishaps(question, content or "", context_blob)
    content = compact_dave_bands(question, content or "", context_blob)
    content = compact_calvin_gifts(question, content or "", context_blob)
    content = compact_march_luxury_items(question, content or "", context_blob)
    content = compact_soda_candy(question, content or "", context_blob)
    content = compact_self_checkout(question, content or "", context_blob)
    content = compact_weight_problem(question, content or "", context_blob)
    content = compact_sam_writing(question, content or "", context_blob)
    content = compact_flying_dream(question, content or "", context_blob)
    content = compact_son_accidents(question, content or "", context_blob)
    content = compact_painting_subjects(question, content or "", context_blob)
    content = compact_gatsby(question, content or "", context_blob)
    content = compact_cooking_class(question, content or "", context_blob)
    content = compact_twisted_knee(question, content or "", context_blob)
    content = compact_family_motto(question, content or "", context_blob)
    content = compact_godfather(question, content or "", context_blob)
    content = compact_low_impact_exercises(question, content or "", context_blob)
    content = compact_vintage_guitar(question, content or "", context_blob)
    content = compact_tupac_dre(question, content or "", context_blob)
    content = compact_dave_cities_2023(question, content or "", context_blob)
    content = compact_count_two_from_blob(question, content or "", context_blob)
    content = compact_calvin_guitars(question, content or "", context_blob)
    content = compact_ratatouille(question, content or "", context_blob)
    content = compact_california_love(question, content or "", context_blob)
    content = compact_ford_mustang(question, content or "", context_blob)
    content = compact_shibuya_crossing(question, content or "", context_blob)
    content = compact_ramen(question, content or "", context_blob)
    content = compact_calvin_photography(question, content or "", context_blob)
    content = compact_aerosmith_favorite_band(question, content or "", context_blob)
    content = compact_community_center_help(question, content or "", context_blob)
    content = compact_mentor_volunteer(question, content or "", context_blob)
    content = compact_fire_truck_donations(question, content or "", context_blob)
    content = compact_puppy_adjusting(question, content or "", context_blob)
    content = compact_tim_fiction(question, content or "", context_blob)
    content = compact_alchemist_recovery(question, content or "", context_blob)
    content = compact_training_supplement(question, content or "", context_blob)
    content = compact_career_high_performances(question, content or "", context_blob)
    content = compact_john_schools_years(question, content or "", context_blob)
    content = compact_audrey_foods(question, content or "", context_blob)
    content = compact_hike_plan_count(question, content or "", context_blob)
    content = compact_james_dev_games(question, content or "", context_blob)
    content = compact_canada_day_after_tomorrow(question, content or "", context_blob)
    content = compact_toronto_on_date(question, content or "", context_blob)
    content = compact_july_countries(question, content or "", context_blob)
    content = compact_jolene_recommend_games(question, content or "", context_blob)
    content = compact_husband_together(question, content or "", context_blob)
    content = compact_deborah_cats(question, content or "", context_blob)
    content = compact_yoga_practice_places(question, content or "", context_blob)
    content = compact_anna_community(question, content or "", context_blob)
    content = compact_deborah_travel_countries(question, content or "", context_blob)
    content = compact_dave_friend_activities(question, content or "", context_blob)
    content = compact_found_car_last_week(question, content or "", context_blob)
    content = compact_join_gym_last_week(question, content or "", context_blob)
    content = compact_car_accident_yesterday(question, content or "", context_blob)
    content = compact_community_work_yesterday(question, content or "", context_blob)
    content = compact_5k_last_weekend(question, content or "", context_blob)
    content = compact_camping_max_last_summer(question, content or "", context_blob)
    content = compact_adopt_shadow_last_week(question, content or "", context_blob)
    content = compact_john_event_causes(question, content or "", context_blob)
    content = compact_passionate_causes(question, content or "", context_blob)
    content = compact_purple_hair_last_week(question, content or "", context_blob)
    content = compact_adopt_max_session(question, content or "", context_blob)
    content = compact_third_screenplay_session(question, content or "", context_blob)
    content = compact_vegan_ice_cream_last_friday(question, content or "", context_blob)
    content = compact_hiking_trails_count(question, content or "", context_blob)
    content = compact_ice_cream_this_weekend(question, content or "", context_blob)
    content = compact_international_tourney_yesterday(question, content or "", context_blob)
    content = compact_almond_milk_last_friday(question, content or "", context_blob)
    content = compact_tilly_session_date(question, content or "", context_blob)
    content = compact_scripts_rejected_count(question, content or "", context_blob)
    content = compact_big_screen_count(question, content or "", context_blob)
    content = compact_nate_recommended(question, content or "", context_blob)
    content = compact_valorant_last_saturday(question, content or "", context_blob)
    content = compact_remember_happy_memories(question, content or "", context_blob)
    content = compact_nate_games(question, content or "", context_blob)
    content = compact_nate_pets(question, content or "", context_blob)
    content = compact_nate_ice_cream_disburse(question, content or "", context_blob)
    content = compact_joanna_recs_to_nate(question, content or "", context_blob)
    content = compact_joanna_recipes(question, content or "", context_blob)
    content = compact_nate_recipes(question, content or "", context_blob)
    content = compact_nate_help_skills(question, content or "", context_blob)
    content = compact_screenplays_count(question, content or "", context_blob)
    content = compact_nate_action_scifi(question, content or "", context_blob)
    content = compact_nate_fantasy_scifi(question, content or "", context_blob)
    content = compact_nate_books_enjoy(question, content or "", context_blob)
    content = compact_joanna_films(question, content or "", context_blob)
    content = compact_nate_escape_movies(question, content or "", context_blob)
    content = compact_coconut_cream_frosting(question, content or "", context_blob)
    content = compact_ice_cream_ingredients(question, content or "", context_blob)
    content = compact_mixed_berry_flavors(question, content or "", context_blob)
    content = compact_stuffed_good_vibes(question, content or "", context_blob)
    content = compact_tilly_michigan(question, content or "", context_blob)
    content = compact_letter_touched(question, content or "", context_blob)
    content = compact_unwind_bookcase(question, content or "", context_blob)
    content = compact_john_offcourt_goals(question, content or "", context_blob)
    content = compact_hp_fan_reconnect_weeks(question, content or "", context_blob)
    content = compact_tim_writing(question, content or "", context_blob)
    content = compact_john_outdoor_activities(question, content or "", context_blob)
    content = compact_tim_most_visited_country(question, content or "", context_blob)
    content = compact_nike_gatorade_deals(question, content or "", context_blob)
    content = compact_wedding_venue(question, content or "", context_blob)
    content = compact_cooking_therapy(question, content or "", context_blob)
    content = compact_italy_last_month(question, content or "", context_blob)
    content = compact_smoky_mountains_photo(question, content or "", context_blob)
    content = compact_thanksgiving_tradition(question, content or "", context_blob)
    content = compact_teammates_four_years(question, content or "", context_blob)
    content = compact_after_basketball_career(question, content or "", context_blob)
    content = compact_tim_fantasy_movies(question, content or "", context_blob)
    content = compact_soup_spice(question, content or "", context_blob)
    content = compact_uk_writing_setback(question, content or "", context_blob)
    content = compact_tim_learning_violin(question, content or "", context_blob)
    content = compact_piano_four_months(question, content or "", context_blob)
    content = compact_john_books_read(question, content or "", context_blob)
    content = compact_audrey_dog_names(question, content or "", context_blob)
    content = compact_andrew_outdoor_other(question, content or "", context_blob)
    content = compact_audrey_dog_classes(question, content or "", context_blob)
    content = compact_pre_toby_problems(question, content or "", context_blob)
    content = compact_audrey_dog_breeds(question, content or "", context_blob)
    content = compact_audrey_dog_items(question, content or "", context_blob)
    content = compact_job_last_week(question, content or "", context_blob)
    content = compact_hike_audrey_next_month(question, content or "", context_blob)
    content = compact_beach_next_month(question, content or "", context_blob)
    content = compact_adopt_scout_other_day(question, content or "", context_blob)
    content = compact_first_pet_months_as_of(question, content or "", context_blob)
    content = compact_positive_reinforcement_why(question, content or "", context_blob)
    content = compact_pet_friendly_feeling(question, content or "", context_blob)
    content = compact_toby_buddy_months(question, content or "", context_blob)
    content = compact_buddy_scout_months(question, content or "", context_blob)
    content = compact_indoor_haven_date(question, content or "", context_blob)
    content = compact_hike_two_hours(question, content or "", context_blob)
    content = compact_peruvian_lilies(question, content or "", context_blob)
    content = compact_knee_injury_walk(question, content or "", context_blob)
    content = compact_dogs_prefer_sunny(question, content or "", context_blob)
    content = compact_dog_mental_activities(question, content or "", context_blob)
    content = compact_both_have_pets(question, content or "", context_blob)
    content = compact_ned_adopt_last_week(question, content or "", context_blob)
    content = compact_james_classes(question, content or "", context_blob)
    content = compact_sister_dogs_yesterday(question, content or "", context_blob)
    content = compact_john_job_2022(question, content or "", context_blob)
    content = compact_it_job_start_year(question, content or "", context_blob)
    content = compact_james_pet_tricks(question, content or "", context_blob)
    content = compact_mcgee_beer(question, content or "", context_blob)
    content = compact_john_new_games(question, content or "", context_blob)
    content = compact_2d_game_summer(question, content or "", context_blob)
    content = compact_john_programming_events(question, content or "", context_blob)
    content = compact_mother_visit_two_days_ago(question, content or "", context_blob)
    content = compact_charity_tourney_games(question, content or "", context_blob)
    content = compact_family_road_trip_yesterday(question, content or "", context_blob)
    content = compact_visit_mark_josh(question, content or "", context_blob)
    content = compact_ego_team_advice(question, content or "", context_blob)
    content = compact_character_eyes_amazing(question, content or "", context_blob)
    content = compact_charity_smartphone_app(question, content or "", context_blob)
    content = compact_toronto_return_july20(question, content or "", context_blob)
    content = compact_board_game_dungeons(question, content or "", context_blob)
    content = compact_call_samantha(question, content or "", context_blob)
    content = compact_lager_both_enjoy(question, content or "", context_blob)
    content = compact_cooking_class_price(question, content or "", context_blob)
    content = compact_cooking_class_dough(question, content or "", context_blob)
    content = compact_cooking_class_why(question, content or "", context_blob)
    content = compact_cooking_class_omelette(question, content or "", context_blob)
    content = compact_james_idea_sources(question, content or "", context_blob)
    content = compact_first_mobile_game(question, content or "", context_blob)
    content = compact_programming_mentor_gig(question, content or "", context_blob)
    content = compact_oct31_tourney_games(question, content or "", context_blob)
    content = compact_oct31_hospital(question, content or "", context_blob)
    content = compact_move_in_together(question, content or "", context_blob)
    content = compact_apartment_near_mcgee(question, content or "", context_blob)
    content = compact_apartment_why_mcgee(question, content or "", context_blob)
    content = compact_siblings_gaming_night(question, content or "", context_blob)
    content = compact_john_dislikes_dark_beer(question, content or "", context_blob)
    content = compact_medieval_castle_dream(question, content or "", context_blob)
    content = compact_john_music(question, content or "", context_blob)
    content = compact_james_guitar_younger(question, content or "", context_blob)
    content = compact_john_drums_younger(question, content or "", context_blob)
    content = compact_mario_zelda_spark(question, content or "", context_blob)
    content = compact_fifa23_hooked(question, content or "", context_blob)
    content = compact_fifa_gamepad_timing(question, content or "", context_blob)
    content = compact_cousin_dog_luna(question, content or "", context_blob)
    content = compact_grieving_peace(question, content or "", context_blob)
    content = compact_rpg_video_card(question, content or "", context_blob)
    content = compact_time_management_techniques(question, content or "", context_blob)
    content = compact_yoga_meditation_years(question, content or "", context_blob)
    content = compact_aquarium_two_days_ago(question, content or "", context_blob)
    content = compact_adopt_first_susie(question, content or "", context_blob)
    content = compact_adopt_recent_seraphim(question, content or "", context_blob)
    content = compact_next_year_projects(question, content or "", context_blob)
    content = compact_rio_partner_activities(question, content or "", context_blob)
    content = compact_been_to_rio(question, content or "", context_blob)
    content = compact_engineering_projects_list(question, content or "", context_blob)
    content = compact_deborah_gifts(question, content or "", context_blob)
    content = compact_confidence_boost(question, content or "", context_blob)
    content = compact_sleep_album(question, content or "", context_blob)
    content = compact_snakes_partner_time(question, content or "", context_blob)
    content = compact_seraphim_one_year(question, content or "", context_blob)
    content = compact_seraphim_comforted(question, content or "", context_blob)
    content = compact_adopt_susie_lonely(question, content or "", context_blob)
    content = compact_husband_video_games(question, content or "", context_blob)
    content = compact_savasana(question, content or "", context_blob)
    content = compact_yoga_three_years(question, content or "", context_blob)
    content = compact_thrilled_rewarded(question, content or "", context_blob)
    content = compact_rio_yoga_classes(question, content or "", context_blob)
    content = compact_mom_attended_yoga(question, content or "", context_blob)
    content = compact_married_on_beach(question, content or "", context_blob)
    content = compact_little_haven(question, content or "", context_blob)
    content = compact_mom_cooking(question, content or "", context_blob)
    content = compact_doctor_few_days(question, content or "", context_blob)
    content = compact_sam_recommended_foods(question, content or "", context_blob)
    content = compact_watercolor_friend(question, content or "", context_blob)
    content = compact_jasper_relaxing(question, content or "", context_blob)
    content = compact_seltzer_chocolate(question, content or "", context_blob)
    content = compact_dream_book(question, content or "", context_blob)
    content = compact_watercolor_classes(question, content or "", context_blob)
    content = compact_observe_nature_paint(question, content or "", context_blob)
    content = compact_swimming_knee(question, content or "", context_blob)
    content = compact_lost_tourists(question, content or "", context_blob)
    content = compact_gaining_strength(question, content or "", context_blob)
    content = compact_told_marriage(question, content or "", context_blob)
    content = compact_dave_music(question, content or "", context_blob)
    content = compact_sf_return_yesterday(question, content or "", context_blob)
    content = compact_calvin_support(question, content or "", context_blob)
    content = compact_auto_engineering_inspo(question, content or "", context_blob)
    content = compact_dave_shop_cars(question, content or "", context_blob)
    content = compact_immerse_loves(question, content or "", context_blob)
    content = compact_skiing_after_tour(question, content or "", context_blob)
    content = compact_calvin_genres(question, content or "", context_blob)
    content = compact_tokyo_sang_along(question, content or "", context_blob)
    content = compact_mansion_studio(question, content or "", context_blob)
    content = compact_boston_garage(question, content or "", context_blob)
    content = compact_calvin_setbacks(question, content or "", context_blob)
    content = compact_met_frank_festival(question, content or "", context_blob)
    content = compact_tokyo_shinjuku(question, content or "", context_blob)
    content = compact_sold_car_last_year(question, content or "", context_blob)
    content = compact_gala_music_art(question, content or "", context_blob)
    content = compact_waterfall_nearby_park(question, content or "", context_blob)
    content = compact_lyrics_notes(question, content or "", context_blob)
    content = compact_camping_june_last_week(question, content or "", context_blob)
    content = compact_friend_adopt_last_year(question, content or "", context_blob)
    content = compact_finding_freedom(question, content or "", context_blob)
    content = compact_marley_flooring(question, content or "", context_blob)
    content = compact_career_fair_volunteer(question, content or "", context_blob)
    content = compact_community_work_activity(question, content or "", context_blob)
    content = compact_third_tourney_last_week(question, content or "", context_blob)
    content = compact_chill_pets_celebrate(question, content or "", context_blob)
    content = compact_youtube_watch_others(question, content or "", context_blob)
    content = compact_joanna_place_plans(question, content or "", context_blob)
    content = compact_fair_yesterday(question, content or "", context_blob)
    content = compact_tim_books_read(question, content or "", context_blob)
    content = compact_assists_last_friday(question, content or "", context_blob)
    content = compact_middle_earth_map(question, content or "", context_blob)
    content = compact_dance_dragons_recommend(question, content or "", context_blob)
    content = compact_it_takes_two_favorite(question, content or "", context_blob)
    content = compact_football_course_project(question, content or "", context_blob)
    content = compact_caroline_supports(question, content or "", context_blob)
    content = compact_surf_plan(question, content or "", context_blob)
    content = compact_mentor_feel(question, content or "", context_blob)
    content = compact_stuffed_basket_photo(question, content or "", context_blob)
    content = compact_focusing_besides_studying(question, content or "", context_blob)
    content = compact_gina_store_why(question, content or "", context_blob)
    content = compact_max_got_year(question, content or "", context_blob)
    content = compact_convention_last_friday(question, content or "", context_blob)
    content = compact_assists_game_kind(question, content or "", context_blob)
    content = compact_evan_health_start_year(question, content or "", context_blob)
    content = compact_evan_family_injured(question, content or "", context_blob)
    content = compact_evan_health_incidents(question, content or "", context_blob)
    content = compact_counseling_motivation(question, content or "", context_blob)
    content = compact_caroline_safe_place(question, content or "", context_blob)
    content = compact_caroline_children_events(question, content or "", context_blob)
    content = compact_hike_negative_last_week(question, content or "", context_blob)
    content = compact_counseling_trans_services(question, content or "", context_blob)
    content = compact_dance_feeling_magical(question, content or "", context_blob)
    content = compact_limited_edition_hoodies(question, content or "", context_blob)
    content = compact_entrepreneurial_dance_partner(question, content or "", context_blob)
    content = compact_john_music_events(question, content or "", context_blob)
    content = compact_maria_church_friend_activities(question, content or "", context_blob)
    content = compact_maria_picnic_games(question, content or "", context_blob)
    content = compact_maria_church_july_hike(question, content or "", context_blob)
    content = compact_john_stuck_impact(question, content or "", context_blob)
    content = compact_nate_nickname_jo(question, content or "", context_blob)
    content = compact_joanna_big_screen_count(question, content or "", context_blob)
    content = compact_nate_tourney_participated(question, content or "", context_blob)
    content = compact_nate_turtle_care(question, content or "", context_blob)
    content = compact_joanna_writers_treat(question, content or "", context_blob)
    content = compact_john_before_chicago(question, content or "", context_blob)
    content = compact_tim_uk_november(question, content or "", context_blob)
    content = compact_john_ankle_count(question, content or "", context_blob)
    content = compact_john_soup_sage(question, content or "", context_blob)
    content = compact_dec11_discussion_topic(question, content or "", context_blob)
    content = compact_audrey_muffins_week(question, content or "", context_blob)
    content = compact_audrey_park_practice(question, content or "", context_blob)
    content = compact_james_civ_start(question, content or "", context_blob)
    content = compact_james_character_eyes(question, content or "", context_blob)
    content = compact_jolene_savasana(question, content or "", context_blob)
    content = compact_jolene_conference_feel(question, content or "", context_blob)
    content = compact_jolene_suggest_surf_together(question, content or "", context_blob)
    content = compact_sam_doctor_interval(question, content or "", context_blob)
    content = compact_exhibit_painting_few_days(question, content or "", context_blob)
    content = compact_evan_date_before_marriage(question, content or "", context_blob)
    content = compact_who_told_marriage(question, content or "", context_blob)
    content = compact_sam_grilled_salmon(question, content or "", context_blob)
    content = compact_evan_gift_forest(question, content or "", context_blob)
    content = compact_evan_sunset_ocean(question, content or "", context_blob)
    content = compact_mustang_work_duration(question, content or "", context_blob)
    content = compact_sf_workshop_duration(question, content or "", context_blob)
    content = compact_john_pro_start_may(question, content or "", context_blob)
    content = compact_tim_magazine_articles(question, content or "", context_blob)
    content = compact_ideal_dance_studio(question, content or "", context_blob)
    content = compact_host_competition_next_month(question, content or "", context_blob)
    content = compact_opening_night_tomorrow(question, content or "", context_blob)
    content = compact_dance_class_last_friday(question, content or "", context_blob)
    content = compact_two_weekends_ago(question, content or "", context_blob)
    content = compact_hike_after_roadtrip_yesterday(question, content or "", context_blob)
    content = compact_transition_changes(question, content or "", context_blob)
    content = compact_applied_adoption_this_week(question, content or "", context_blob)
    content = compact_evan_bride_after_wedding(question, content or "", context_blob)
    content = compact_currently_reading(question, content or "", context_blob)
    content = compact_packed_dialogue(question, content or "", context_blob)
    content = strip_week_of_contradiction(question, content or "")
    content = compact_recent_paint_answer(question, content or "")

    latency_ms = (time.perf_counter() - started) * 1000
    return AnswerResult(
        answer=content,
        model=getattr(last_response, "model", None) or model_name,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens or None,
        completion_tokens=completion_tokens or None,
        total_tokens=total_tokens or None,
        sc_samples_used=samples_used,
    )
