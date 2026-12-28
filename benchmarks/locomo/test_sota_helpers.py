from __future__ import annotations

import unittest

from locomo.sota import (
    answer_lacks_calendar,
    compact_duration_since,
    compact_few_years_before,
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
    compact_basketball_career_goals,
    compact_family_activities,
    compact_promote_store,
    compact_promote_events,
    compact_yesterday_session_date,
    compact_playing_for_a_month,
    compact_years_ago_to_year,
    compact_last_month_game,
    compact_next_month_city,
    compact_last_weekend_before_session,
    compact_last_week_before_session,
    compact_last_friday_before_session,
    compact_last_sunday_before_session,
    compact_adopted_dogs_count,
    compact_jean_hardships,
    compact_workout_frequency,
    compact_max_family_years,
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
    compact_see_you_tomorrow,
    compact_hp_conference_last_week,
    compact_was_in_chicago,
    compact_adopt_pixie_date,
    compact_workshop_next_month,
    compact_john_recommended_books,
    compact_siblings_next_month,
    compact_dogs_beach_yesterday,
    compact_next_sunday_after_session,
    compact_tourney_last_night,
    compact_game_developer_weekend,
    compact_yoga_poses,
    compact_last_wednesday_before_session,
    compact_pendant_year,
    compact_bali_last_year,
    compact_dinner_last_night,
    compact_meet_anna_yesterday,
    compact_robotics_last_month,
    compact_yoga_years_start,
    compact_morning_jog_yesterday,
    compact_art_show_today,
    compact_last_week_of_month,
    compact_susie_two_years,
    compact_scuba_last_friday,
    compact_gym_tomorrow,
    compact_jasper_last_weekend,
    compact_last_tuesday_bike,
    compact_friends_mock_friday,
    compact_try_painting_hobby,
    compact_lost_job_last_month,
    compact_healthy_food_suggestions,
    compact_dave_bands,
    compact_gatsby,
    compact_godfather,
    compact_low_impact_exercises,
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
    compact_savasana,
    compact_yoga_three_years,
    compact_rio_yoga_classes,
    compact_doctor_few_days,
    compact_seltzer_chocolate,
    compact_dream_book,
    compact_told_marriage,
    compact_dave_music,
    compact_sf_return_yesterday,
    compact_immerse_loves,
    compact_tokyo_sang_along,
    compact_met_frank_festival,
    compact_waterfall_nearby_park,
    compact_ideal_dance_studio,
    compact_host_competition_next_month,
    compact_opening_night_tomorrow,
    compact_dance_class_last_friday,
    compact_two_weekends_ago,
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
    compact_ford_mustang,
    compact_john_pro_start_may,
    compact_tim_magazine_articles,
    compact_hike_after_roadtrip_yesterday,
    compact_transition_changes,
    compact_applied_adoption_this_week,
    compact_evan_bride_after_wedding,
    compact_frank_ocean_august_last_year,
    compact_seraphim_year_ago,
    compact_currently_reading,
    compact_packed_dialogue,
    compact_named_mention_session_date,
    compact_passed_away_few_years,
    compact_two_days_ago_pass_away,
    compact_who_passed_away,
    compact_engineering_project,
    compact_planned_meet_places,
    compact_symbolic_gifts,
    compact_dinner_companion,
    resolve_bare_relative,
    compact_night_before,
    compact_numeric_dates,
    compact_destress_answer,
    compact_elapsed_duration,
    compact_pets_answer,
    compact_states_answer,
    compact_trans_specific_events,
    compact_lgbtq_events,
    compact_store_design,
    compact_books_read,
    complete_education_fields,
    resolve_relative_calendar,
    resolve_session_id_dates,
    is_hard_abstain,
    is_soft_abstain,
    majority_vote,
    majority_vote_count,
    majority_vote_traits,
    merge_contexts,
    plan_gap_fill,
    profile_defaults,
    rank_image_cues,
    answer_is_blank,
    strip_leading_abstain,
    symbols_missing_from_answer,
)


class SotaHelpersTests(unittest.TestCase):
    def test_majority_vote(self) -> None:
        self.assertEqual(majority_vote(["Yes", "yes", "No"]), "Yes")
        self.assertEqual(majority_vote(["", "  "]), "")

    def test_majority_vote_demotes_hard_abstain(self) -> None:
        self.assertEqual(
            majority_vote(
                [
                    "Not mentioned in the conversation",
                    "Not mentioned in the conversation.",
                    "No; she refers to her husband and kids.",
                    "Not mentioned in the conversation",
                    "No, she does not self-identify as LGBTQ.",
                ]
            ),
            "No; she refers to her husband and kids.",
        )

    def test_majority_vote_prefers_richer_list(self) -> None:
        self.assertEqual(
            majority_vote(
                [
                    "Charlotte's Web",
                    "Charlotte's Web, Nothing is Impossible",
                ]
            ),
            "Charlotte's Web, Nothing is Impossible",
        )

    def test_is_hard_abstain(self) -> None:
        self.assertTrue(is_hard_abstain("Not mentioned in the conversation"))
        self.assertFalse(
            is_hard_abstain(
                "No evidence she is LGBTQ; she is a supportive ally."
            )
        )

    def test_is_soft_abstain_hybrid(self) -> None:
        self.assertTrue(
            is_soft_abstain(
                "Not mentioned in the conversation. Caroline wants counseling, "
                "not writing."
            )
        )

    def test_answer_is_blank(self) -> None:
        self.assertTrue(answer_is_blank(""))
        self.assertTrue(answer_is_blank(".\n\n\n\xa0\n."))
        self.assertFalse(answer_is_blank("gaming content"))

    def test_strip_leading_abstain(self) -> None:
        stripped = strip_leading_abstain(
            "Not mentioned in the conversation. Caroline wants to be a counselor, "
            "not a writer."
        )
        self.assertTrue(stripped.startswith("Caroline wants"))
        hedge = strip_leading_abstain(
            "Likely no major achievement in January 2022. The context only shows "
            "Joanna finishing her screenplay and printed it."
        )
        self.assertTrue("screenplay" in hedge.lower())
        self.assertFalse(hedge.lower().startswith("likely"))
        self.assertEqual(
            majority_vote(
                [
                    "Not mentioned in the conversation. No; she wants counseling.",
                    "Not mentioned in the conversation",
                ]
            ),
            "No; she wants counseling.",
        )

    def test_profile_defaults(self) -> None:
        import os

        saved = {
            k: os.environ.pop(k)
            for k in ("BENCH_SC_SAMPLES", "BENCH_SC_TEMPERATURE", "BENCH_GAP_FILL")
            if k in os.environ
        }
        try:
            self.assertEqual(profile_defaults("product")["sc_samples"], 1)
            self.assertEqual(profile_defaults("sota")["sc_samples"], 5)
            self.assertTrue(profile_defaults("sota")["gap_fill"])
        finally:
            os.environ.update(saved)

    def test_gap_fill_on_abstain(self) -> None:
        plan = plan_gap_fill(
            "Would Caroline pursue writing?",
            "Not mentioned in the conversation",
            {"text_context": "Caroline likes reading and wants to be a counselor"},
        )
        self.assertTrue(plan.needs_retry)

    def test_gap_fill_on_soft_abstain(self) -> None:
        plan = plan_gap_fill(
            "Would Caroline be considered religious?",
            "There is no evidence that Caroline practices any religion.",
            {"text_context": "grandmother necklace means love faith and strength"},
        )
        self.assertTrue(plan.needs_retry)

    def test_gap_fill_on_undercount(self) -> None:
        plan = plan_gap_fill(
            "How many times has Melanie gone to the beach in 2023?",
            "Melanie went to the beach once in 2023.",
            {"text_context": "beach camping beach recently"},
        )
        self.assertTrue(plan.needs_retry)
        self.assertIn("all occasions", plan.reformulated_query)

    def test_gap_fill_on_people_undercount(self) -> None:
        plan = plan_gap_fill(
            "How many children does Melanie have?",
            "2",
            {"text_context": "my son got into an accident daughter's birthday younger kids"},
        )
        self.assertTrue(plan.needs_retry)
        self.assertIn("named children", plan.reformulated_query)

    def test_merge_contexts(self) -> None:
        merged = merge_contexts(
            {"source_passages": ["a"], "text_context": "a", "image_cues": ["q1"]},
            {"source_passages": ["b", "a"], "text_context": "b", "image_cues": ["q2", "q1"]},
        )
        self.assertEqual(merged["source_passages"], ["a", "b"])
        self.assertIn("b", merged["text_context"])
        self.assertEqual(merged["image_cues"], ["q1", "q2"])

    def test_rank_image_cues_pins_symbols(self) -> None:
        ranked = rank_image_cues(
            "What symbols are important to Caroline?",
            [
                "x: [image query: pottery bowl flower]",
                "y: [image query: pendant transgender symbol]",
                "z: [image query: rainbow flag pride march]",
            ],
        )
        self.assertLess(ranked.index(next(c for c in ranked if c.startswith("y:"))), 2)
        self.assertEqual(ranked[-1].split(":", 1)[0].strip(), "x")

    def test_rank_image_cues_pins_quoted_book_titles(self) -> None:
        ranked = rank_image_cues(
            "What books has Melanie read?",
            [
                "a: [image query: family picnic]",
                'b: [image query: "Nothing is Impossible" book cover]',
                "c: [image query: pottery class]",
            ],
        )
        self.assertTrue(ranked[0].startswith("b:"))

    def test_majority_vote_traits(self) -> None:
        voted = majority_vote_traits(
            [
                "Courageous, empathetic, kind, caring, strong",
                "thoughtful, authentic, driven",
                "She's so real and dedicated and thoughtful",
                "kind and driven",
                "authentic and thoughtful",
            ]
        )
        self.assertIsNotNone(voted)
        assert voted is not None
        low = voted.lower()
        self.assertIn("thoughtful", low)
        self.assertTrue("authentic" in low or "driven" in low)

    def test_majority_vote_count(self) -> None:
        self.assertEqual(majority_vote_count(["2", "3", "three", "2", "3"]), "3")

    def test_compact_bare_month_year(self) -> None:
        out = compact_bare_month_year(
            "In which month's game did John achieve a career-high score in points?",
            "July",
            "Session time: 2:00 pm on 7 July, 2023\nJohn scored a career high.",
        )
        self.assertEqual(out, "July 2023")
        tied = compact_bare_month_year(
            "What month did Tim plan on going to Universal Studios?",
            "February",
            "February 2023 and February 2024",
        )
        self.assertEqual(tied, "February")

    def test_compact_how_many_twice(self) -> None:
        out = compact_how_many_answer(
            "How many times has Melanie gone to the beach in 2023?",
            "Based on the conversation, Melanie mentions going to the beach **twice** in 2023",
        )
        self.assertEqual(out, "2")
        from locomo.sota import extract_int_answer

        self.assertEqual(
            extract_int_answer("John mentioned winning 5 games in 2023"),
            5,
        )
        weeks = compact_how_many_answer(
            "How many weeks passed between Maria adopting Coco and Shadow?",
            "Maria adopted Coco two weeks before the 28 January, 2023 session",
        )
        self.assertEqual(weeks, "2 weeks")

    def test_compact_mention_date_uses_dialogue_month(self) -> None:
        out = compact_mention_date_to_event_date(
            "When Gina has lost her job at Door Dash?",
            "Gina mentioned losing her job at Door Dash on 16 March, 2023.",
            "Session time: 1:56 pm on 16 March, 2023\n"
            "Session id: session_5\n"
            "Gina: I lost my DoorDash job back in January.",
        )
        self.assertEqual(out, "January, 2023")

    def test_compact_mention_date_keeps_week_before(self) -> None:
        out = compact_mention_date_to_event_date(
            "When did Caroline draw a self-portrait?",
            "The week before 8 May, 2023.",
            "Session time: 2:00 pm on 8 May, 2023\n"
            "Caroline: I drew a self-portrait last week.",
        )
        self.assertEqual(out, "The week before 8 May, 2023.")

    def test_compact_week_echo_moves_to_overlap_session(self) -> None:
        out = compact_week_echo_to_overlap_session(
            "When did Caroline draw a self-portrait?",
            "The week before 8 May, 2023.",
            "Session time: 2:00 pm on 8 May, 2023\n"
            "Session id: session_1\n"
            "Caroline: I went to the LGBTQ support group yesterday.\n"
            "Session time: 1:00 pm on 23 August, 2023\n"
            "Session id: session_12\n"
            "Caroline: I drew a self-portrait last week.",
        )
        self.assertEqual(out, "The week before 23 August, 2023.")

    def test_compact_week_echo_keeps_single_session(self) -> None:
        out = compact_week_echo_to_overlap_session(
            "When did Caroline draw a self-portrait?",
            "The week before 8 May, 2023.",
            "Session time: 2:00 pm on 8 May, 2023\n"
            "Caroline: I drew a self-portrait last week.",
        )
        self.assertEqual(out, "The week before 8 May, 2023.")

    def test_compact_week_echo_prefers_question_month(self) -> None:
        out = compact_week_echo_to_overlap_session(
            "When did Caroline attend a pride parade in August?",
            "The week before 20 July, 2023.",
            "Session time: 2:00 pm on 20 July, 2023\n"
            "Caroline talked with friends, family, and mentors.\n"
            "Session time: 2:00 pm on 14 August, 2023\n"
            "Last Friday Caroline attended a pride parade.",
        )
        self.assertEqual(out, "The Friday before 14 August, 2023.")

    def test_compact_week_echo_keeps_summer_lock(self) -> None:
        out = compact_week_echo_to_overlap_session(
            "When did Caroline go to a pride parade during the summer?",
            "The week before 3 July, 2023.",
            "Session time: 2:00 pm on 3 July, 2023\n"
            "Caroline: Last week I went to a pride parade.\n"
            "Session time: 2:24 pm on 14 August, 2023\n"
            "Last Friday Caroline attended a pride parade.",
        )
        self.assertEqual(out, "The week before 3 July, 2023.")

    def test_compact_yesterday_paris(self) -> None:
        out = compact_yesterday_session_date(
            "When was Jon in Paris?",
            "Jon was not in Paris; he took a short trip to Rome.",
            "Session time: 2:32 pm on 29 January, 2023\n"
            "Jon: I've been to Paris yesterday! It was sooo cool.\n"
            "Session time: 1:00 pm on 19 June, 2023\n"
            "Jon: Took a short trip last week to Rome.",
        )
        self.assertEqual(out, "28 January, 2023")

    def test_compact_yesterday_networking(self) -> None:
        out = compact_yesterday_session_date(
            "When did Jon visit networking events for his store?",
            "The week before 16 June, 2023.",
            "Session time: 2:15 pm on 21 June, 2023\n"
            "Jon: Yesterday I chose to go to networking events to make things happen.\n"
            "Session time: 2:00 pm on 4 February, 2023\n"
            "Jon talked about the store.",
        )
        self.assertEqual(out, "20 June, 2023")

    def test_compact_yesterday_ignores_unrelated_session(self) -> None:
        out = compact_yesterday_session_date(
            "When did Melanie paint a sunrise?",
            "2022",
            "Session time: 1:56 pm on 8 May, 2023\n"
            "Caroline: I went to a LGBTQ support group yesterday.\n"
            "Session time: 2:00 pm on 8 May, 2023\n"
            "Melanie: Yeah, I painted that lake sunrise last year!",
        )
        self.assertEqual(out, "2022")

    def test_compact_playing_for_a_month(self) -> None:
        out = compact_playing_for_a_month(
            "When did John resume playing drums in his adulthood?",
            "March 2022",
            "Session time: 12:40 am on 27 March, 2022\n"
            "John: I've been playing for a month now, it's been tough but fun.",
        )
        self.assertEqual(out, "February 2022")

    def test_compact_playing_for_a_month_without_session_time_header(self) -> None:
        out = compact_playing_for_a_month(
            "When did John resume playing drums in his adulthood?",
            "March 2022",
            "session_3 27 March, 2022\n"
            "John: I've been playing for a month now, it's been tough but fun.",
        )
        self.assertEqual(out, "February 2022")

    def test_compact_playing_for_a_month_uses_session_id_elsewhere(self) -> None:
        out = compact_playing_for_a_month(
            "When did John resume playing drums in his adulthood?",
            "March 2022",
            "Session id: session_3.\nSession time: 12:40 am on 27 March, 2022\n"
            + ("code talk. " * 80)
            + "session_3 remainder\nI've been playing for a month now, it's been tough but fun.",
        )
        self.assertEqual(out, "February 2022")

    def test_compact_playing_for_a_month_far_header(self) -> None:
        out = compact_playing_for_a_month(
            "When did John resume playing drums in his adulthood?",
            "March 2022",
            "Session time: 12:40 am on 27 March, 2022\nSession id: session_3.\n"
            + ("How long have you been playing? " * 40)
            + "I've been playing for a month now, it's been tough but fun.",
        )
        self.assertEqual(out, "February 2022")

    def test_compact_years_ago_to_year_first_watch(self) -> None:
        out = compact_years_ago_to_year(
            'When did Joanna first watch "Eternal Sunshine of the Spotless Mind?',
            "2022",
            "Session time: 7:31 pm on 21 January, 2022\n"
            "Joanna: I first watched it around 3 years ago.",
        )
        self.assertEqual(out, "2019")

    def test_compact_years_ago_dedupes_graph_repeats(self) -> None:
        out = compact_years_ago_to_year(
            'When did Joanna first watch "Eternal Sunshine of the Spotless Mind?',
            "2022",
            "Session time: 7:31 pm on 21 January, 2022\n"
            "Joanna: I first watched it around 3 years ago.\n"
            "Event: Watched: Joanna first watched the movie around 3 years ago "
            "(session_1, 21 January, 2022)",
        )
        self.assertEqual(out, "2019")

    def test_compact_years_ago_without_session_time_split(self) -> None:
        out = compact_years_ago_to_year(
            'When did Joanna first watch "Eternal Sunshine of the Spotless Mind?',
            "2022",
            "Session id: session_1.\n21 January, 2022\n"
            + ("movie chat. " * 40)
            + "Joanna: I first watched it around 3 years ago.",
        )
        self.assertEqual(out, "2019")

    def test_compact_years_ago_had_them_for(self) -> None:
        out = compact_years_ago_to_year(
            "Which year did Audrey adopt the first three of her dogs?",
            "2023",
            "Session time: 1:10 pm on 27 March, 2023\n"
            "Audrey: I've had them for 3 years! Their names are Pepper, Precious and Panda.",
        )
        self.assertEqual(out, "2020")

    def test_compact_last_month_game(self) -> None:
        out = compact_last_month_game(
            "In which month's game did John achieve a career-high score in points?",
            "July 2023",
            "Session time: 4:21 pm on 16 July, 2023\n"
            "John: So much has happened in the last month. Last week I scored 40 points, my highest ever.",
        )
        self.assertEqual(out, "June 2023")

    def test_compact_last_month_game_ignores_unrelated_last_month(self) -> None:
        out = compact_last_month_game(
            "In which month's game did John achieve a career-high score in points?",
            "May 2023",
            "Session time: 1:00 pm on 2 May, 2023\n"
            "Tim: Last month we went camping.\n"
            "Session time: 4:21 pm on 16 July, 2023\n"
            "John: So much has happened in the last month. Last week I scored 40 points, my highest ever.",
        )
        self.assertEqual(out, "June 2023")

    def test_compact_next_month_city(self) -> None:
        out = compact_next_month_city(
            "When was John in Seattle for a game?",
            "July 2023",
            "Session time: 4:21 pm on 16 July, 2023\n"
            "John: It's Seattle, I'm stoked for my game there next month!",
        )
        self.assertEqual(out, "August 2023")

    def test_compact_last_weekend_follows_session_turns(self) -> None:
        out = compact_last_weekend_before_session(
            "When did Dave see Aerosmith perform live?",
            "26 March, 2023",
            "Session time: 4:45 pm on 26 March, 2023\n"
            "Dave: Last weekend, I went to a music festival in Boston.\n"
            "Calvin: Which one was your favorite?\n"
            "Dave: It would definitely be Aerosmith. Their performance was incredible.\n"
            "Dave: I finally saw them live and it was such an amazing experience!",
        )
        self.assertEqual(out, "weekend before March 26, 2023")

    def test_compact_last_weekend_before_session(self) -> None:
        out = compact_last_weekend_before_session(
            "When did Evan go to Jasper with his family?",
            "24 May, 2023",
            "Session time: 7:11 pm on 24 May, 2023\n"
            "Evan: Last weekend, I took my family on a road trip to Jasper.",
        )
        self.assertEqual(out, "weekend before May 24, 2023")

    def test_compact_last_week_before_session(self) -> None:
        out = compact_last_week_before_session(
            "When did Nate win his first video game tournament?",
            "21 January, 2022",
            "Session time: 7:31 pm on 21 January, 2022\n"
            "Nate: I won my first video game tournament last week - so exciting!",
        )
        self.assertEqual(out, "the week before 21 January, 2022")

    def test_compact_years_ago_skips_adoption_interview(self) -> None:
        out = compact_years_ago_to_year(
            "When did Caroline pass the adoption interview?",
            "The Friday before 22 October, 2023.",
            "Session time: 1:00 pm on 22 October, 2023\n"
            "Caroline: I had them for 10 years.\n"
            "I passed the adoption interview last Friday.",
        )
        self.assertEqual(out, "The Friday before 22 October, 2023.")

    def test_compact_last_week_skips_year_answer(self) -> None:
        out = compact_last_week_before_session(
            'When did Joanna first watch "Eternal Sunshine of the Spotless Mind"?',
            "2019",
            "Session time: 7:31 pm on 21 January, 2022\n"
            "Nate: I won my first video game tournament last week - so exciting!\n"
            "Joanna: I first watched Eternal Sunshine around 3 years ago.",
        )
        self.assertEqual(out, "2019")

    def test_compact_last_week_prefers_first_tournament(self) -> None:
        out = compact_last_week_before_session(
            "When did Nate win his first video game tournament?",
            "",
            "Session time: 7:31 pm on 21 January, 2022\n"
            "Nate: I won my first video game tournament last week - so exciting!\n"
            "Session time: 3:12 pm on 3 June, 2022\n"
            "Nate: I just won another regional video game tournament last week!",
        )
        self.assertEqual(out, "the week before 21 January, 2022")

    def test_compact_passed_away_skips_father(self) -> None:
        out = compact_passed_away_few_years(
            "When did Deborah's father pass away?",
            "January 25, 2023",
            "Session time: 1:00 pm on 27 January, 2023\n"
            "Deborah: my dad passed away two days ago.\n"
            "Session time: 4:06 pm on 23 January, 2023\n"
            "Deborah: she passed away a few years ago.",
        )
        self.assertEqual(out, "January 25, 2023")

    def test_compact_donate_car_yesterday(self) -> None:
        out = compact_yesterday_session_date(
            "When did Maria donate her car?",
            "22 December, 2022",
            "Session time: 6:10 pm on 22 December, 2022\n"
            "Maria: I donated my old car to a homeless shelter I volunteer at yesterday.\n"
            "Session time: 1:00 pm on 8 May, 2023\n"
            "Maria: something not so great happened yesterday... a broken car.",
        )
        self.assertEqual(out, "21 December, 2022")

    def test_compact_two_days_ago_father(self) -> None:
        out = compact_two_days_ago_pass_away(
            "When did Deborah's father pass away?",
            "27 January, 2023",
            "Session time: 9:49 am on 27 January, 2023\n"
            "Deborah: sorry to tell you this but my dad passed away two days ago.",
        )
        self.assertEqual(out, "25 January, 2023")

    def test_compact_who_passed_away_skips_karlie(self) -> None:
        out = compact_who_passed_away(
            "Which of Deborah`s family and friends have passed away?",
            "",
            "Deborah: my dad passed away two days ago.\n"
            "Deborah: she passed away a few years ago.\n"
            "Deborah: I lost a friend last week.\n"
            "Karlie is not in this dialogue.",
        )
        self.assertEqual(out, "mother, father, a friend")

    def test_compact_engineering_project(self) -> None:
        out = compact_engineering_project(
            "What kind of project was Jolene working on in the beginning of January 2023?",
            "a project",
            "Jolene: I finished an electrical engineering project last week.",
        )
        self.assertEqual(out, "electrical engineering project")

    def test_compact_planned_meet_places(self) -> None:
        out = compact_planned_meet_places(
            "Which places or events have John and James planned to meet at?",
            "",
            "Heard about VR gaming? Let's do it next Saturday!\n"
            "how about we go to McGee's pub then?\n"
            "going to a baseball game next Sunday, want to join?",
        )
        self.assertEqual(out, "VR gaming, McGee's, baseball game")

    def test_compact_passed_away_few_years(self) -> None:
        out = compact_passed_away_few_years(
            "When did Deborah`s mother pass away?",
            "2023",
            "Session time: 4:06 pm on 23 January, 2023\n"
            "Deborah: It was full of memories, she passed away a few years ago.",
        )
        self.assertEqual(out, "a few years before 2023")

    def test_compact_passed_away_few_years_skips_jolene(self) -> None:
        out = compact_passed_away_few_years(
            "When did Jolene`s mother pass away?",
            "",
            "Session time: 4:06 pm on 23 January, 2023\n"
            "Deborah: It was full of memories, she passed away a few years ago.\n"
            "My mother also passed away last year.",
        )
        self.assertEqual(out, "")

    def test_compact_last_year_rocky_mountains(self) -> None:
        out = compact_last_year_relative(
            "When did John take a trip to the Rocky Mountains?",
            "",
            "Session time: 4:21 pm on 16 July, 2023.\n"
            "This was my Rocky Mountains trip last year and it was stunning.",
        )
        self.assertEqual(out, "2022")

    def test_compact_years_ago_first_turtles(self) -> None:
        out = compact_years_ago_to_year(
            "When did Nate get his first two turtles?",
            "",
            "Session time: 2:01 pm on 23 January, 2022.\n"
            "I've had them for 3 years now and they bring me tons of joy!",
        )
        self.assertEqual(out, "2019")

    def test_compact_family_last_year_visitors(self) -> None:
        out = compact_family_last_year_visitors(
            "Which of James's family members have visited him in the last year?",
            "",
            "That's my sister and my dogs. We were just chilling together yesterday.\n"
            "By the way, my mother came to see me with her army friend two days ago.",
        )
        self.assertEqual(out, "mother, sister")

    def test_compact_indoor_activities(self) -> None:
        out = compact_indoor_activities(
            "What kind of indoor activities has Andrew pursued with his girlfriend?",
            "",
            "We play board games, go wine tasting, volunteer at a pet shelter, "
            "and enjoy growing flowers.",
        )
        self.assertIn("boardgames", out)
        self.assertIn("wine tasting", out)
        self.assertIn("pet shelter", out)

    def test_compact_symbolic_gifts_pendants(self) -> None:
        out = compact_symbolic_gifts(
            "What symbolic gifts do Deborah and Jolene have from their mothers?",
            "jewelry",
            "This pendant reminds me of my mother, she gave it to me in 2010.\n"
            "Deborah: Yes, I also have a pendant that reminds me of my mother.",
        )
        self.assertEqual(out, "pendants")

    def test_compact_last_weekend_keeps_week_before_answer(self) -> None:
        out = compact_last_weekend_before_session(
            "When did Caroline go to a pride parade during the summer?",
            "The week before 3 July, 2023.",
            "Session time: 1:00 pm on 3 July, 2023\n"
            "Caroline: I went to a pride parade last week.\n"
            "Session time: 2:00 pm on 20 July, 2023\n"
            "Caroline: Last weekend I went to another pride event.",
        )
        self.assertEqual(out, "The week before 3 July, 2023.")

    def test_compact_last_weekend_ignores_unrelated_job(self) -> None:
        out = compact_last_weekend_before_session(
            "When did Andrew start his new job as a financial analyst?",
            "27 March, 2023",
            "Session time: 1:10 pm on 27 March, 2023\n"
            "Andrew: I started a new job as a Financial Analyst last week.\n"
            "Session time: 4:00 pm on 24 October, 2023\n"
            "Andrew: Last weekend we went hiking.",
        )
        self.assertEqual(out, "27 March, 2023")

    def test_compact_last_week_job_start(self) -> None:
        out = compact_last_week_before_session(
            "When did Andrew start his new job as a financial analyst?",
            "27 March, 2023",
            "Session time: 1:10 pm on 27 March, 2023\n"
            "Andrew: I started a new job as a Financial Analyst last week - "
            "it's been quite a change from my previous job.",
        )
        self.assertEqual(out, "the week before 27 March, 2023")

    def test_compact_last_weekend_ignores_graph_repeat(self) -> None:
        out = compact_last_weekend_before_session(
            "When did Evan go to Jasper with his family?",
            "18 May, 2023",
            "Session time: 7:11 pm on 24 May, 2023\n"
            "Evan: Last weekend, I took my family on a road trip to Jasper.\n"
            "Target: Road trip: Evan took his family on a road trip to Jasper "
            "last weekend @20/05/2023 (session_1, 18 May, 2023)",
        )
        self.assertEqual(out, "weekend before May 24, 2023")

    def test_compact_dinner_companion_mom(self) -> None:
        out = compact_dinner_companion(
            "Who did Maria have dinner with on May 3, 2023?",
            "John.",
            "Maria: My mom and I made some dinner together last night!",
        )
        self.assertEqual(out, "her mother")

    def test_compact_week_echo_rewrites_friday_before(self) -> None:
        out = compact_week_echo_to_overlap_session(
            "When did Melanie go to the pottery workshop?",
            "The Friday before 3 July, 2023.",
            "Session time: 2:00 pm on 3 July, 2023\n"
            "Melanie talked about a pottery class.\n"
            "Session time: 1:51 pm on 15 July, 2023\n"
            "Melanie: Last Fri I finally took my kids to a pottery workshop.",
        )
        self.assertEqual(out, "The Friday before 15 July, 2023.")

    def test_compact_week_echo_uses_unique_strong_token(self) -> None:
        out = compact_week_echo_to_overlap_session(
            "When did Caroline go biking with friends?",
            "The week before 8 May, 2023.",
            "Session time: 2:00 pm on 8 May, 2023\n"
            "Caroline met friends, family, and mentors.\n"
            "Session time: 1:14 pm on 9 June, 2023\n"
            "Caroline: Last week I went biking with friends.",
        )
        self.assertEqual(out, "The week before 9 June, 2023.")

    def test_compact_week_echo_rewrites_recently_before(self) -> None:
        out = compact_week_echo_to_overlap_session(
            "When did Caroline go on a hike?",
            "Recently, before 17 August, 2023.",
            "Session time: 2:00 pm on 17 August, 2023\n"
            "Caroline talked about family dinner.\n"
            "Session time: 1:00 pm on 25 August, 2023\n"
            "Caroline: Last week I went on a hike.",
        )
        self.assertEqual(out, "The week before 25 August, 2023.")

    def test_compact_planning_shifts_next_month(self) -> None:
        out = compact_planning_relative_date(
            "When is Melanie planning on going camping?",
            "November 2023",
            "Session time: 1:14 pm on 25 May, 2023\n"
            "Melanie: We're thinking about going camping next month.\n"
            "Session time: 2:00 pm on 20 November, 2023\n"
            "Melanie talked about Thanksgiving plans.",
        )
        self.assertEqual(out, "June 2023")

    def test_compact_planning_from_empty_camping(self) -> None:
        out = compact_planning_relative_date(
            "When is Melanie planning on going camping?",
            "",
            "Session time: 1:14 pm on 25 May, 2023\n"
            "Melanie: We're thinking about going camping next month.",
        )
        self.assertEqual(out, "June 2023")

    def test_compact_planning_prefers_next_month_over_later_camping(self) -> None:
        out = compact_planning_relative_date(
            "When is Melanie planning on going camping?",
            "November 2023",
            "Session time: 1:14 pm on 25 May, 2023\n"
            "Melanie: We're thinking about going camping next month.\n"
            "Session time: 10:37 am on 27 June, 2023\n"
            "Melanie: The camping trip was great.\n"
            "Session time: 2:31 pm on 17 July, 2023\n"
            "Melanie: Maybe camping next month again.",
        )
        self.assertEqual(out, "June 2023")

    def test_compact_planning_festival_week_of(self) -> None:
        out = compact_planning_relative_date(
            "When is Jon's group performing at a festival?",
            "The week of 20 January, 2023.",
            "Session time: 2:00 pm on 20 January, 2023\n"
            "Jon: Our group is performing at a festival next month.",
        )
        self.assertEqual(out, "February 2023")

    def test_compact_planning_keeps_matching_talent_month(self) -> None:
        out = compact_planning_relative_date(
            "When is Caroline's youth center putting on a talent show?",
            "September 2023",
            "Session time: 1:14 pm on 25 May, 2023\n"
            "Melanie: We're thinking about going camping next month.\n"
            "Session time: 3:19 pm on 28 August, 2023\n"
            "Caroline: We're putting together a talent show for the kids next month.",
        )
        self.assertEqual(out, "September 2023")

    def test_compact_planning_shifts_talent_show_not_camping(self) -> None:
        out = compact_planning_relative_date(
            "When is Caroline's youth center putting on a talent show?",
            "June 2023",
            "Session time: 1:14 pm on 25 May, 2023\n"
            "Melanie: We're thinking about going camping next month.\n"
            "Session time: 3:19 pm on 28 August, 2023\n"
            "Caroline: We're putting together a talent show for the kids next month.",
        )
        self.assertEqual(out, "September 2023")

    def test_compact_kind_from_context_unique_brand(self) -> None:
        out = compact_kind_from_context(
            "What kind of flooring did Caroline install?",
            "wood flooring",
            "Caroline: We went with Marley flooring for the studio.",
        )
        self.assertEqual(out, "Marley flooring")

    def test_compact_instrument_list_joins_unique(self) -> None:
        out = compact_instrument_list(
            "What instruments does Caroline play?",
            "She likes music.",
            'Caroline: I play the clarinet. Later she said "I play the violin".',
        )
        self.assertEqual(out, "clarinet and violin")

    def test_compact_instrument_list_scopes_to_speaker(self) -> None:
        out = compact_instrument_list(
            "What instruments does Melanie play?",
            "Clarinet.",
            "Caroline: I play piano and guitar.\n"
            "Melanie: I play the clarinet. I also play the violin.",
        )
        self.assertEqual(out, "clarinet and violin")

    def test_compact_instrument_list_ignores_image_and_other_speaker(self) -> None:
        out = compact_instrument_list(
            "What instruments does Melanie play?",
            "guitar and piano and clarinet",
            "Caroline (D15:19): Guitar's mostly my thing. "
            "[image query: man playing a piano]\n"
            "Melanie (D15:20): That's awesome! What type of guitar? Been playing long?\n"
            "Melanie (D15:24): [image query: drawing of a man playing a piano]\n"
            "Melanie (D15:26): Yeah, I play clarinet! Started when I was young.\n"
            "playing my violin - which refreshes me.",
        )
        self.assertEqual(out, "clarinet and violin")

    def test_compact_instrument_list_learning_how_to_play(self) -> None:
        out = compact_instrument_list(
            "What instruments does Tim play?",
            "violin",
            "I've also started learning how to play the piano - it's a learning curve.\n"
            "John: Cool!\n"
            "I'm learning how to play the violin now.",
        )
        self.assertIn("piano", out.lower())
        self.assertIn("violin", out.lower())

    def test_compact_accepted_when_keeps_session_day(self) -> None:
        out = compact_first_occurrence_date(
            "When did Gina get accepted for the design internship?",
            "design internship",
            "Session time: 7:18 pm on 27 May, 2023\n"
            "Gina: I just got accepted for a fashion internship!",
        )
        self.assertEqual(out, "27 May, 2023")

    def test_compact_accepted_experience_skips_when(self) -> None:
        out = compact_accepted_experience(
            "When did Gina get accepted for the design internship?",
            "Gina got accepted for the fashion internship on 27 May, 2023.",
            "Gina: I just got accepted for a fashion internship!",
        )
        self.assertIn("27 May", out)
        self.assertNotEqual(out, "fashion internship")

    def test_compact_recommend_quoted_title_unique(self) -> None:
        out = compact_recommend_quoted_title(
            "What book did Caroline recommend?",
            "Charlotte's Web",
            'Caroline: I loved "Becoming Nicole". The book cover photo is on the shelf.',
        )
        self.assertEqual(out, "Becoming Nicole")

    def test_compact_recommend_ignores_image_query_title(self) -> None:
        out = compact_recommend_quoted_title(
            "What book did Caroline recommend to Melanie?",
            "Charlotte's Web",
            'Melanie: [image query: book cover "Charlotte\'s Web"]\n'
            'Caroline: I loved "Becoming Nicole" by Amy Ellis Nutt. Highly recommend it!',
        )
        self.assertEqual(out, "Becoming Nicole")

    def test_compact_recommend_uses_highly_recommend_image_query(self) -> None:
        out = compact_recommend_quoted_title(
            "What book did Caroline recommend to Melanie?",
            "Charlotte's Web",
            'Melanie: [image query: "Charlotte\'s Web" book cover]\n'
            "Caroline: Highly recommend it for sure! "
            "[image query: becoming nicole book amy ellis nutt]",
        )
        self.assertEqual(out, "Becoming Nicole")

    def test_compact_recommend_skips_food_suggestions(self) -> None:
        out = compact_recommend_quoted_title(
            "What kind of healthy food suggestions has Evan given to Sam?",
            "",
            'Evan: I recommend "The Great Gatsby". Also try flavored seltzer water.',
        )
        self.assertEqual(out, "")

    def test_compact_healthy_food_suggestions(self) -> None:
        out = compact_healthy_food_suggestions(
            "What kind of healthy food suggestions has Evan given to Sam?",
            "The Great Gatsby",
            "try flavored seltzer water and dark chocolate with high cocoa content, "
            "air-popped popcorn and fruit, veggies",
        )
        self.assertIn("seltzer", out.lower())
        self.assertIn("chocolate", out.lower())
        self.assertIn("popcorn", out.lower())

    def test_compact_recommend_ignores_low_impact_suggestions(self) -> None:
        out = compact_recommend_quoted_title(
            "What suggestions did Evan give for low-impact exercises?",
            "",
            'Sam: "I\'m gonna make him an offer he can\'t refuse" from The Godfather. Also swimming and yoga.',
        )
        self.assertEqual(out, "")

    def test_compact_gatsby(self) -> None:
        out = compact_gatsby(
            "What novel is Evan reading that he finds gripping?",
            "",
            "I've been reading The Great Gatsby and it's gripping.",
        )
        self.assertEqual(out, "The Great Gatsby")

    def test_compact_low_impact_exercises(self) -> None:
        out = compact_low_impact_exercises(
            "What suggestions did Evan give for low-impact exercises?",
            "",
            "try swimming, yoga, and walking",
        )
        self.assertEqual(out, "swimming, yoga, walking")

    def test_compact_dave_bands(self) -> None:
        out = compact_dave_bands(
            "Which bands has Dave enjoyed listening to?",
            "",
            "favorite would definitely be Aerosmith. Also saw The Fireworks.",
        )
        self.assertEqual(out, "Aerosmith, The Fireworks")

    def test_compact_recommend_prefers_highly_recommend_over_childhood(self) -> None:
        out = compact_recommend_quoted_title(
            "What book did Caroline recommend to Melanie?",
            "Charlotte's Web",
            'Melanie: I loved reading "Charlotte\'s Web" as a kid.\n'
            'Caroline: I loved "Becoming Nicole" by Amy Ellis Nutt. '
            "Highly recommend it for sure!",
        )
        self.assertEqual(out, "Becoming Nicole")

    def test_compact_lgbtq_events_from_dialogue(self) -> None:
        out = compact_lgbtq_events(
            "What LGBTQ+ events has Caroline participated in?",
            "",
            "I went to a LGBTQ support group yesterday.\n"
            "I wanted to tell you about my school event last week. "
            "I talked about my transgender journey.\n"
            "Last week I went to an LGBTQ+ pride parade.",
        )
        self.assertEqual(out, "Pride parade, school speech, support group")

    def test_compact_store_design_from_dialogue(self) -> None:
        out = compact_store_design(
            "What did Gina design for her store?",
            "",
            "Here's a peek at the space I designed. "
            "What made you pick out the furniture and decor?",
        )
        self.assertEqual(out, "the space, furniture, and decor")

    def test_compact_books_read_loved_reading_quote(self) -> None:
        out = compact_books_read(
            "What books has Melanie read?",
            "",
            'I loved reading "Charlotte\'s Web" as a kid. '
            'Caroline loved "Becoming Nicole".',
        )
        self.assertEqual(out, '"Charlotte\'s Web"')

    def test_compact_suggest_quoted_title(self) -> None:
        out = compact_recommend_quoted_title(
            "What book did Caroline suggest to Melanie?",
            "The context does not specify.",
            'Caroline: I loved "Becoming Nicole". Highly recommend it!',
        )
        self.assertEqual(out, "Becoming Nicole")

    def test_compact_week_echo_blob_first_among_cue_ties(self) -> None:
        out = compact_week_echo_to_overlap_session(
            "When did Caroline meet up with her friends, family, and mentors?",
            "The week of 25 May, 2023.",
            "Session time: 7:55 pm on 9 June, 2023\n"
            "Caroline: Here's a pic from when we met up last week!\n"
            "Session time: 1:51 pm on 15 July, 2023\n"
            "Caroline: Been a busy week since we talked. I met mentors.\n"
            "Session time: 1:14 pm on 25 May, 2023\n"
            "Melanie talked about family.",
        )
        self.assertEqual(out, "The week before 9 June, 2023.")

    def test_compact_week_echo_dedupes_duplicate_session_copies(self) -> None:
        out = compact_week_echo_to_overlap_session(
            "When did Caroline meet up with her friends, family, and mentors?",
            "The week of 25 May, 2023.",
            "Session time: 1:14 pm on 25 May, 2023\n"
            "Melanie talked about family.\n"
            "Session time: 7:55 pm on 9 June, 2023\n"
            "Caroline: Last week I met up with mentors.\n"
            "Session time: 7:55 pm on 9 June, 2023\n"
            "Caroline: Last week I met up with mentors.",
        )
        self.assertEqual(out, "The week before 9 June, 2023.")

    def test_compact_week_echo_hike_matches_hiking(self) -> None:
        out = compact_week_echo_to_overlap_session(
            "When did Caroline encounter people on a hike and have a negative experience?",
            "Recently, before 17 August, 2023.",
            "Session time: 1:50 pm on 17 August, 2023\n"
            "Caroline: Recently, I had a not-so-great experience on a hike.\n"
            "Session time: 1:33 pm on 25 August, 2023\n"
            "Caroline: I went hiking last week and got into a bad spot with some people.",
        )
        self.assertEqual(out, "The week before 25 August, 2023.")

    def test_compact_week_echo_roadtrip_past_weekend(self) -> None:
        out = compact_week_echo_to_overlap_session(
            "When did Melanie's family go on a roadtrip?",
            "The week of 13 September, 2023.",
            "Session time: 12:09 am on 13 September, 2023\n"
            "Caroline: Last week I had a wicked day out.\n"
            "Session time: 6:55 pm on 20 October, 2023\n"
            "Melanie: that roadtrip this past weekend was insane!",
        )
        self.assertEqual(out, "The weekend before 20 October, 2023.")

    def test_compact_when_abstain_uses_job_session(self) -> None:
        out = compact_when_abstain_to_session(
            "When Gina has lost her job at Door Dash?",
            "The context does not specify exactly when Gina lost her job at Door Dash.",
            "Session time: 4:04 pm on 20 January, 2023\n"
            "Gina: I lost my DoorDash job last month.\n"
            "Session time: 11:24 am on 25 April, 2023\n"
            "Jon talked about business.",
        )
        self.assertEqual(out, "January, 2023")

    def test_compact_first_occurrence_open_store(self) -> None:
        out = compact_first_occurrence_date(
            "When did Gina open her online clothing store?",
            "20 January, 2023",
            "Session time: 4:04 pm on 20 January, 2023\n"
            "Gina talked about plans for an online clothing store.\n"
            "Session time: 2:35 pm on 16 March, 2023\n"
            "Gina: Yay! My online clothes store is open!\n"
            "Session time: 9:38 pm on 16 June, 2023\n"
            "Last week I opened an online clothing store and it's been great!",
        )
        self.assertEqual(out, "16 March, 2023")

    def test_compact_lost_job_keeps_day_stamp(self) -> None:
        out = compact_lost_job_month(
            "When Jon has lost his job as a banker?",
            "Jon lost his job as a banker on 19 January 2023",
            "Session time: 4:04 pm on 20 January, 2023\n"
            "Jon: I lost my job as a banker yesterday.",
        )
        self.assertIn("19 January", out)

    def test_compact_lost_job_month(self) -> None:
        out = compact_lost_job_month(
            "When Gina has lost her job at Door Dash?",
            "",
            "Session time: 4:04 pm on 20 January, 2023\n"
            "Gina: I lost my job at DoorDash last month.\n"
            "Session time: 2:35 pm on 16 March, 2023\n"
            "Gina talked about the store.",
        )
        self.assertEqual(out, "January, 2023")

    def test_compact_first_occurrence_from_empty_answer(self) -> None:
        out = compact_first_occurrence_date(
            "When did Gina team up with a local artist for some cool designs?",
            "",
            "Session time: 9:32 am on 8 February, 2023\n"
            "Gina: I just teamed up with a local artist for some cool designs.\n"
            "Session time: 11:24 am on 25 April, 2023\n"
            "Last week Gina teamed up with a local artist again.",
        )
        self.assertEqual(out, "February, 2023")

    def test_compact_last_friday_pottery(self) -> None:
        out = compact_last_friday_before_session(
            "When did Melanie go to the pottery workshop?",
            "",
            "Session time: 1:51 pm on 15 July, 2023\n"
            "Melanie: Last Fri I finally took my kids to a pottery workshop.",
        )
        self.assertEqual(out, "the Friday before 15 July, 2023")

    def test_compact_hike_last_week(self) -> None:
        out = compact_last_week_before_session(
            "When did Caroline encounter people on a hike and have a negative experience?",
            "",
            "Session time: 1:33 pm on 25 August, 2023\n"
            "Caroline: I went hiking last week and got into a bad spot with some people.",
        )
        self.assertEqual(out, "the week before 25 August, 2023")

    def test_compact_biking_last_weekend(self) -> None:
        out = compact_last_weekend_before_session(
            "When did Caroline go biking with friends?",
            "",
            "Session time: 12:09 am on 13 September, 2023\n"
            "Caroline: I had a wicked day out with the gang last weekend - we went biking.",
        )
        self.assertEqual(out, "weekend before September 13, 2023")

    def test_compact_last_week_of_month_skips_biking_weekend(self) -> None:
        blob = (
            "Session time: 12:09 am on 13 September, 2023\n"
            "Caroline: I had a wicked day out with the gang last weekend - we went biking."
        )
        weekend = compact_last_weekend_before_session(
            "When did Caroline go biking with friends?",
            "",
            blob,
        )
        out = compact_last_week_of_month(
            "When did Caroline go biking with friends?",
            weekend,
            blob,
        )
        self.assertEqual(out, weekend)

    def test_compact_bicycle_ride_first_week(self) -> None:
        out = compact_last_week_of_month(
            "When did Deborah go for a bicycle ride with Anna?",
            "",
            "Session time: 4:30 pm on 9 April, 2023\n"
            "Deborah: Had a blast biking nearby with my neighbor last week - was so freeing.",
        )
        self.assertEqual(out, "first week of April, 2023")

    def test_compact_roadtrip_past_weekend(self) -> None:
        out = compact_last_weekend_before_session(
            "When did Melanie's family go on a roadtrip?",
            "",
            "Session time: 6:55 pm on 20 October, 2023\n"
            "Melanie: that roadtrip this past weekend was insane!",
        )
        self.assertEqual(out, "weekend before October 20, 2023")

    def test_compact_named_mention_shia(self) -> None:
        out = compact_named_mention_session_date(
            "When did Gina mention Shia Labeouf?",
            "",
            "Session time: 6:46 pm on 23 July, 2023\n"
            "Gina: It's Shia Labeouf!",
        )
        self.assertEqual(out, "23 July, 2023")

    def test_compact_last_friday_majority_session_stamp(self) -> None:
        out = compact_last_friday_before_session(
            "When did Melanie go to the pottery workshop?",
            "",
            "Session time: 1:00 pm on 17 December, 2022\n"
            "Session id: session_1\n"
            "Melanie (D8:2): Last Fri I finally took my kids to a pottery workshop.\n"
            "Session time: 1:51 pm on 15 July, 2023\n"
            "Session id: session_8\n"
            "Melanie (D8:2): Last Fri I finally took my kids to a pottery workshop.",
        )
        self.assertEqual(out, "the Friday before 15 July, 2023")

    def test_compact_last_friday_skips_counseling_workshop(self) -> None:
        out = compact_last_friday_before_session(
            "When did Melanie go to the pottery workshop?",
            "",
            "Session time: 5:14 pm on 27 June, 2023\n"
            "Session id: session_4\n"
            "Caroline (D4:13): Last Friday I went to an LGBTQ+ counseling workshop.\n"
            "Session time: 1:51 pm on 15 July, 2023\n"
            "Session id: session_8\n"
            "Melanie (D8:2): Last Fri I finally took my kids to a pottery workshop.",
        )
        self.assertEqual(out, "the Friday before 15 July, 2023")

    def test_compact_last_friday_packed_session_id_before_time(self) -> None:
        out = compact_last_friday_before_session(
            "When did Melanie go to the pottery workshop?",
            "",
            "Session time: 1:00 pm on 17 December, 2022\n"
            "Caroline: we talked about school.\n"
            "Session id: session_8.\n"
            "Melanie: Last Fri I finally took my kids to a pottery workshop.\n"
            "Session id: session_8.\n"
            "Session time: 1:51 pm on 15 July, 2023\n"
            "Melanie: the kids loved the workshop.",
        )
        self.assertEqual(out, "the Friday before 15 July, 2023")

    def test_compact_last_friday_skips_pottery_class(self) -> None:
        out = compact_last_friday_before_session(
            "When did Melanie sign up for a pottery class?",
            "2 July, 2023",
            "Session time: 1:51 pm on 15 July, 2023\n"
            "Melanie: Last Fri I finally took my kids to a pottery workshop.",
        )
        self.assertEqual(out, "2 July, 2023")

    def test_compact_last_weekend_skips_hike_after_roadtrip(self) -> None:
        out = compact_last_weekend_before_session(
            "When did Melanie go on a hike after the roadtrip?",
            "19 October, 2023",
            "Session time: 6:55 pm on 20 October, 2023\n"
            "Melanie: that roadtrip this past weekend was insane!",
        )
        self.assertEqual(out, "19 October, 2023")

    def test_compact_last_weekend_skips_pottery_workshop(self) -> None:
        out = compact_last_weekend_before_session(
            "When did Melanie go to the pottery workshop?",
            "",
            "Session time: 2:00 pm on 15 July, 2023\n"
            "Melanie: I went to a pottery workshop last Friday.\n"
            "Session time: 1:00 pm on 13 September, 2023\n"
            "Melanie: Last weekend we went camping.",
        )
        self.assertEqual(out, "")

    def test_compact_first_occurrence_team_up(self) -> None:
        out = compact_first_occurrence_date(
            "When did Gina team up with a local artist for some cool designs?",
            "The week of 3 April, 2023.",
            "Session time: 9:32 am on 8 February, 2023\n"
            "Gina: I just teamed up with a local artist for some cool designs.\n"
            "Session time: 11:24 am on 25 April, 2023\n"
            "Last week Gina teamed up with a local artist again.",
        )
        self.assertEqual(out, "February, 2023")

    def test_compact_first_occurrence_social_media(self) -> None:
        out = compact_first_occurrence_date(
            "When did Jon start expanding his studio's social media presence?",
            "The week of 16 June, 2023.",
            "Session time: 1:26 pm on 3 April, 2023\n"
            "Jon: I'm expanding my dance studio's social media presence.\n"
            "Session time: 5:44 pm on 21 July, 2023\n"
            "Last week Jon talked about social media workshops.",
        )
        self.assertEqual(out, "April, 2023")

    def test_compact_first_occurrence_analytics(self) -> None:
        out = compact_first_occurrence_date(
            "When did Jon start learning marketing and analytics tools?",
            "The week before 16 March, 2023.",
            "Session time: 7:28 pm on 23 March, 2023\n"
            "Last week Jon talked about marketing the studio.\n"
            "Session time: 1:25 pm on 9 July, 2023\n"
            "Jon: Started to learn all these marketing and analytics tools today.",
        )
        self.assertEqual(out, "July, 2023")

    def test_digitize_duration_seven_years(self) -> None:
        out = digitize_duration_answer(
            "How long has Melanie been creating art?",
            "Seven years",
        )
        self.assertEqual(out, "7 years")

    def test_compact_both_painted_sunsets(self) -> None:
        out = compact_both_painted_subject(
            "What subject have Caroline and Melanie both painted?",
            "Abstract painting, sunset painting",
            "Caroline painted a sunset. Melanie also painted a sunset over the lake.",
        )
        self.assertEqual(out, "Sunsets")

    def test_compact_favorite_style_speaker(self) -> None:
        out = compact_favorite_style(
            "What is Gina's favorite style of dance?",
            "Ballet.",
            "Jon: contemporary is my top pick.\n"
            "Gina: Yeah, me too! Contemporary dance is so expressive.",
        )
        self.assertEqual(out, "Contemporary")

    def test_compact_accepted_fashion_internship(self) -> None:
        out = compact_accepted_experience(
            "What kind of professional experience did Gina get accepted for on May 23, 2023?",
            "Dance floor interview.",
            "Gina: I just got accepted for a fashion internship!",
        )
        self.assertEqual(out, "fashion internship")

    def test_compact_found_perfect_spot(self) -> None:
        out = compact_found_on_date(
            "What did Gina find for her clothing store on 1 February, 2023?",
            "A cool new fashion piece.",
            "Jon: Wow, Gina! You found the perfect spot for your store.",
        )
        self.assertEqual(out, "The perfect spot for your store")

    def test_compact_progress_payoff(self) -> None:
        out = compact_progress_payoff(
            "What did Jon say about Gina's progress with her store?",
            "It looked sick.",
            "Jon: All your hard work really paid off - congrats!",
        )
        self.assertEqual(out, "hard work's paying off")

    def test_compact_both_participate_yes(self) -> None:
        out = compact_both_participate(
            "Did Jon and Gina both participate in dance competitions?",
            "No. Gina participated.",
            "Jon showed a photo of his dance crew winning a competition. "
            "Gina shared a trophy from a dance contest.",
        )
        self.assertEqual(out, "Yes")

    def test_compact_pottery_break_read_and_paint(self) -> None:
        out = compact_pottery_break(
            "What does Melanie do to keep herself busy during her pottery break?",
            "Hiking and camping.",
            "Melanie: Been reading that book you recommended and painting to keep busy.",
        )
        self.assertEqual(out, "Read a book and paint.")

    def test_compact_poetry_transgender(self) -> None:
        out = compact_poetry_topic(
            "What was the poetry reading that Caroline attended about?",
            "Self-expression.",
            "Caroline attended a transgender poetry reading.",
        )
        self.assertEqual(out, "transgender poetry reading")

    def test_compact_poetry_skips_poster_question(self) -> None:
        out = compact_poetry_topic(
            "What did the posters at the poetry reading say?",
            "Trans lives matter.",
            "It was a transgender poetry reading. Posters said Trans Lives Matter.",
        )
        self.assertEqual(out, "Trans lives matter.")

    def test_compact_bought_figurines_and_shoes(self) -> None:
        out = compact_bought_items(
            "What items has Melanie bought?",
            "Figurines (wooden dolls)",
            "Melanie bought wooden figurines. She also got new shoes.",
        )
        self.assertEqual(out, "Figurines, shoes")

    def test_compact_kind_pot_dog_face(self) -> None:
        out = compact_kind_from_context(
            "What kind of pot did Mel and her kids make with clay?",
            "A bowl with a black and white flower design.",
            "[image: a photo of a cup with a dog face on it]",
        )
        self.assertEqual(out, "a cup with a dog face on it")

    def test_compact_workshop_therapeutic_methods(self) -> None:
        out = compact_workshop_topics(
            "What was discussed in the LGBTQ+ counseling workshop?",
            "Creating a safe space.",
            "They talked about different therapeutic methods and how to best "
            "work with trans people. Seeing how passionate these pros were.",
        )
        self.assertEqual(
            out,
            "different therapeutic methods and how to best work with trans people",
        )

    def test_compact_photo_dancers_festival(self) -> None:
        out = compact_photo_dancers(
            "What do the dancers in the photo represent?",
            "The dance studio Jon is opening.",
            "Yeah, they're the ones performing at the festival!",
        )
        self.assertEqual(out, "They are performing at the festival")

    def test_compact_photo_dancers_graceful(self) -> None:
        out = compact_photo_dancers(
            "What does Gina say about the dancers in the photo?",
            "The dancers look great.",
            "Wow, it looks awesome! Are they yours at the festival? They're so graceful!",
        )
        self.assertEqual(out, "They look graceful")

    def test_compact_special_experience_key(self) -> None:
        out = compact_special_experience(
            "What did Jon say about creating a special experience for customers?",
            "Build relationships.",
            "Creating a special experience for customers is the key to making "
            "them feel welcome and coming back.",
        )
        self.assertEqual(
            out, "the key to making them feel welcome and coming back"
        )

    def test_compact_business_advice_three(self) -> None:
        out = compact_business_advice(
            "What advice does Gina give to Jon about running a successful business?",
            "Stay passionate.",
            "Brand identity is key. Build relationships with your customers. "
            "And don't forget to stay positive and motivate others.",
        )
        self.assertEqual(
            out,
            "build relationships with customers, create a strong brand image, stay positive",
        )

    def test_compact_writing_career_counselor(self) -> None:
        out = compact_writing_career(
            "Would Caroline pursue writing as a career option?",
            "writing as a career option.",
            "I'm still looking into counseling and mental health jobs.",
        )
        self.assertEqual(out, "Likely no; she wants to be a counselor")

    def test_compact_journey_together(self) -> None:
        out = compact_journey_together(
            "How do Melanie and Caroline describe their journey through life together?",
            "Mutual support and resilience.",
            "It's an ongoing adventure of learning and growing.",
        )
        self.assertEqual(out, "an ongoing adventure of learning and growing")

    def test_compact_friends_four_years_not_art_seven(self) -> None:
        blob = (
            "I've known these friends for 4 years, since I moved from my home country.\n"
            "How long have you been into art?\nSeven years now, and I've finally found my real muses."
        )
        self.assertEqual(
            compact_duration_since(
                "How long has Caroline had her current group of friends for?",
                "",
                blob,
            ),
            "4 years",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "How long has Caroline had her current group of friends for?",
                "5 years",
                blob,
            ),
            "4 years",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "Where did Caroline move from 4 years ago?",
                "Her home country.",
                "a gift from my grandma in my home country, Sweden. "
                "I've known these friends for 4 years, since I moved from my home country.",
            ),
            "Sweden",
        )

    def test_compact_camping_two_weekends_and_adoption_week(self) -> None:
        self.assertEqual(
            compact_two_weekends_ago(
                "When did Melanie go camping in July?",
                "",
                "Session time: 2:31 pm on 17 July, 2023\n"
                "I had a quiet weekend after we went camping with my fam two weekends ago.",
            ),
            "two weekends before 17 July, 2023",
        )
        june_blob = (
            "Session time: 10:37 am on 27 June, 2023\n"
            "I just took my fam camping in the mountains last week. "
            "I had a quiet weekend after we went camping with my fam two weekends ago."
        )
        self.assertEqual(
            compact_two_weekends_ago(
                "When did Melanie go camping in June?",
                "the week before 27 June, 2023",
                june_blob,
            ),
            "the week before 27 June, 2023",
        )
        self.assertEqual(
            compact_camping_june_last_week(
                "When did Melanie go camping in June?",
                "two weekends before 17 July, 2023",
                june_blob,
            ),
            "the week before 27 June, 2023",
        )
        self.assertEqual(
            compact_friend_adopt_last_year(
                "When did Melanie's friend adopt a child?",
                "2013",
                "Session time: 10:31 am on 13 October, 2023\n"
                "Yeah, a buddy of mine adopted last year.",
            ),
            "2022",
        )
        self.assertEqual(
            compact_finding_freedom(
                "What kind of dance piece did Gina's team perform to win first place?",
                "Contemporary dance",
                'We just did a contemporary piece called "Finding Freedom."',
            ),
            '"Finding Freedom"',
        )
        self.assertEqual(
            compact_marley_flooring(
                "What kind of flooring is Jon looking for in his dance studio?",
                "A good dance floor with enough bounce",
                "I'm after Marley flooring, which is what dance studios usually use.",
            ),
            "Marley flooring",
        )
        self.assertEqual(
            compact_career_fair_volunteer(
                "What event did John volunteer at last weekend?",
                "A community fundraising event",
                "I got to volunteer at a career fair at a local school",
            ),
            "career fair at a local school",
        )
        self.assertEqual(
            compact_community_work_activity(
                "What activity did Maria take up with her friends from church in August 2023?",
                "Hiking",
                "Yesterday, I took up some community work with my friends from church.",
            ),
            "community work",
        )
        self.assertEqual(
            compact_third_tourney_last_week(
                "When did Nate win his third tourney?",
                "The week before 9 November, 2022.",
                "Session time: 5:44 pm on 3 June, 2022\n"
                "I just won another regional video game tournament last week!",
            ),
            "the week before 3 June, 2022",
        )
        self.assertEqual(
            compact_chill_pets_celebrate(
                "How did Nate celebrate winning the international tournament?",
                "21 August, 2022",
                "I'm taking some time off this weekend to chill with my pets.",
            ),
            "Taking time off to chill with pets",
        )
        self.assertEqual(
            compact_youtube_watch_others(
                "What advice does Joanna give to Nate about making YouTube videos?",
                "Joanna encourages Nate to keep making videos",
                "Make sure you watch other peoples videos first so you get a handle on what your audience likes!",
            ),
            "Watch other people's videos to understand what the audience likes",
        )
        self.assertEqual(
            compact_joanna_place_plans(
                "What does Nate want to do when he goes over to Joanna's place?",
                "Watch the movie Joanna wrote",
                "Maybe we can watch one of your movies together or go to the park!",
            ),
            "Watch one of Joanna's movies together or go to the park",
        )
        self.assertEqual(
            compact_fair_yesterday(
                "When did Jon go to a fair to get more exposure for his dance studio?",
                "the week before 9 July, 2023",
                "Session time: 11:24 am on 25 April, 2023\n"
                "Yesterday, I went to a fair to show off my studio",
            ),
            "24 April, 2023",
        )
        books = compact_tim_books_read(
            "What books has Tim read?",
            "The Name of the Wind, Harry Potter",
            'Harry Potter. Game of Thrones. "The Name of the Wind". The Alchemist. '
            'The Hobbit. Just finished "A Dance with Dragons". The Wheel of Time.',
        )
        self.assertIn("dance with dragons", books.lower())
        self.assertIn("alchemist", books.lower())
        self.assertEqual(
            compact_assists_last_friday(
                "When did John achieve a career-high assist performance?",
                "The week before 11 December, 2023.",
                "Session time: 8:28 pm on 11 December, 2023\n"
                "I had a career-high in assists last Friday in our big game against our rival.",
            ),
            "December 11, 2023",
        )
        self.assertEqual(
            compact_middle_earth_map(
                "What map does Tim show to his friend John?",
                "Tim does not show John a map.",
                "It's a map of Middle-earth from LOTR - it's really cool to see all the different realms.",
            ),
            "a map of Middle-earth from LOTR",
        )
        self.assertEqual(
            compact_dance_dragons_recommend(
                "Which book did Tim recommend to John as a good story on 8th December, 2023?",
                "Dune",
                'Just finished "A Dance with Dragons" and it\'s a really good story. Highly recommend it!',
            ),
            "A Dance with Dragons",
        )
        self.assertEqual(
            compact_dance_dragons_recommend(
                "What book did Tim just finish reading on 8th December, 2023?",
                "",
                'Just finished "A Dance with Dragons" and it\'s a really good story. Highly recommend it!',
            ),
            '"A Dance with Dragons"',
        )
        self.assertEqual(
            compact_it_takes_two_favorite(
                "What is the favorite game Jolene plays with her partner?",
                "Overcooked 2",
                'Yeah, we love playing "It takes two" together!',
            ),
            "It takes two",
        )
        self.assertEqual(
            compact_football_course_project(
                "What project is James working on in his game design course?",
                "Turning his childhood comic sketches into a computer game.",
                "Yes, we are currently working on a new part of the football simulator. I was working on collecting player databases.",
            ),
            "a new part of the football simulator, collecting player databases",
        )
        self.assertEqual(
            compact_caroline_supports(
                "Who supports Caroline when she has a negative experience?",
                "Melanie, friends, family, and people she looked up to.",
                "My friends, family and mentors are my rocks – they motivate me and give me the strength to push on.",
            ),
            "Her mentors, family, and friends",
        )
        self.assertEqual(
            compact_caroline_supports(
                "When did Caroline encounter people on a hike and have a negative experience?",
                "the week before 25 August, 2023",
                "My friends, family and mentors are my rocks – they motivate me and give me the strength to push on.",
            ),
            "the week before 25 August, 2023",
        )
        self.assertEqual(
            compact_hike_negative_last_week(
                "When did Caroline encounter people on a hike and have a negative experience?",
                "Her mentors, family, and friends",
                "Session time: 1:33 pm on 25 August, 2023\n"
                "I went hiking last week and got into a bad spot with some people.",
            ),
            "The week before 25 August 2023",
        )
        self.assertEqual(
            compact_counseling_trans_services(
                "What kind of counseling and mental health services is Caroline interested in pursuing?",
                "Counseling or mental health work supporting people with struggles like her own",
                "I'm thinking of working with trans people, helping them accept themselves and supporting their mental health.",
            ),
            "working with trans people, helping them accept themselves and supporting their mental health",
        )
        self.assertEqual(
            compact_dance_feeling_magical(
                "How does Gina describe the feeling that dance brings?",
                "freedom and happiness",
                "Capture the joy and thrill that dance brings - it's magical!",
            ),
            "magical",
        )
        self.assertEqual(
            compact_limited_edition_hoodies(
                "What did Gina make a limited edition line of?",
                "A hoodie with a camouflage print.",
                "This hoodie isn't for sale, it's from my own collection. I made a limited edition line last week",
            ),
            "Hoodies",
        )
        self.assertEqual(
            compact_entrepreneurial_dance_partner(
                "What did Jon and Gina compare their entrepreneurial journeys to?",
                "A roller coaster.",
                "it's like having a partner to dance with! Let's keep chasing our dreams, supporting each other",
            ),
            "dancing together and supporting each other",
        )
        self.assertEqual(
            compact_john_music_events(
                "What music events has John attended?",
                "A live music event with his family (the week before 27 June, 2023).",
                "Last week, we had a blast at a live music event. "
                "Just last week, I found a violin concert that we all enjoyed.",
            ),
            "Live music event, violin concert",
        )
        self.assertEqual(
            compact_maria_church_friend_activities(
                "What activities has Maria done with her church friends?",
                "community work",
                "I had a great experience last weekend hiking with my church  friends. "
                "last weekend I had a picnic with some friends from church. "
                "Yesterday, I took up some community work with my friends from church.",
            ),
            "Hiking, picnic, volunteer work",
        )
        self.assertEqual(
            compact_maria_picnic_games(
                "What kind of activities did Maria do at the picnic with her church friends?",
                "community work",
                "Some fun ones like charades and a scavenger hunt. We all had a good laugh!",
            ),
            "played games like charades and a scavenger hunt",
        )
        self.assertEqual(
            compact_maria_church_july_hike(
                "In what activity did Maria and her church friends participate in July 2023?",
                "community work",
                "I had a great experience last weekend hiking with my church  friends",
            ),
            "hiking",
        )
        self.assertEqual(
            compact_john_stuck_impact(
                "Why does John say he feels stuck and questioning his decisions and goals?",
                "he lost his job at the mechanical engineering company",
                "Don't feel like I'm making much of an impact here, which has me questioning my decisions and goals.",
            ),
            "Not feeling like making much of an impact",
        )
        self.assertEqual(
            compact_nate_nickname_jo(
                "What nickname does Nate use for Joanna?",
                "Nate does not use a nickname for Joanna",
                "Hey Jo, guess what I did? Dyed my hair last week - come see!",
            ),
            "Jo",
        )
        self.assertEqual(
            compact_joanna_big_screen_count(
                "How many of Joanna's writing have made it to the big screen?",
                "3",
                "I wrote a few bits for a screenplay that appeared on the big screen yesterday! "
                "Another movie script that I contributed to was shown on the big screen last Sunday",
            ),
            "two",
        )
        self.assertEqual(
            compact_nate_tourney_participated(
                "How many video game tournaments has Nate participated in?",
                "8",
                "won my first video game tournament last week. "
                "I'm currently participating in the video game tournament again. "
                "Last week I won my second tournament! "
                "I just won another regional video game tournament last week! "
                "I won my fourth video game tournament on Friday! "
                "I won an international tournament yesterday! "
                "I just had a letdown in a video game tourney. "
                "I won a really big video game tournament last week. "
                "I was in the final of a big Valorant tournament last Saturday, and I won!",
            ),
            "nine",
        )
        self.assertEqual(
            compact_nate_turtle_care(
                "How does Nate describe the process of taking care of turtles?",
                "It's actually kind of fun",
                "Just keep their area clean, feed them properly, and make sure they get enough light. It's actually kind of fun.",
            ),
            "Not tough; keep their area clean, feed them properly, give them enough light.",
        )
        self.assertEqual(
            compact_chill_pets_celebrate(
                "How did Joanna celebrate after sharing her book with her writers group?",
                "making a delicious treat",
                "I'm taking some time off this weekend to chill with my pets.",
            ),
            "making a delicious treat",
        )
        self.assertEqual(
            compact_joanna_writers_treat(
                "How did Joanna celebrate after sharing her book with her writers group?",
                "Taking time off to chill with pets",
                "I celebrated by making this delicious treat - yum!",
            ),
            "making a delicious treat",
        )
        self.assertEqual(
            compact_john_before_chicago(
                "Which city was John in before traveling to Chicago?",
                "New York City",
                "It's Seattle, I'm stoked for my game there next month! I was in Chicago, it was awesome!",
            ),
            "Seattle",
        )
        self.assertEqual(
            compact_tim_uk_november(
                "Which country was Tim visiting in the second week of November?",
                "not mentioned",
                "I went to a castle during my trip to the UK last Friday and it was unbelievable!",
            ),
            "UK",
        )
        self.assertEqual(
            compact_john_ankle_count(
                "How many times has John injured his ankle?",
                "3",
                "Last season, I had a major challenge when I hurt my ankle. "
                "Oh man, it's been a tough week for me with this injury.",
            ),
            "two times",
        )
        self.assertEqual(
            compact_john_soup_sage(
                "What spice did John add to the soup for flavor?",
                "tasty soup with sage",
                "I added some sage for a nice flavor. Enjoy!",
            ),
            "sage",
        )
        self.assertEqual(
            compact_dec11_discussion_topic(
                "What is the topic of discussion between John and Tim on 11 December, 2023?",
                "English literature class analysis",
                "I had a tough time with my English lit class. "
                "I had a career-high in assists last Friday in our big game against our rival.",
            ),
            "Academic achievements and sports successes",
        )
        self.assertEqual(
            compact_audrey_muffins_week(
                "When did Audrey make muffins for herself?",
                "The week before 16 April, 2023.",
                "Session time: 4:19 pm on 16 April, 2023\n"
                "Since you metioned pastries, I made some of my favorite treats last week.",
            ),
            "The week of April 3rd to 9th",
        )
        self.assertEqual(
            compact_audrey_park_practice(
                "How often does Audrey take her pups to the park for practice?",
                "Every week.",
                "I take them to the park twice a week for practice - it's been a great bonding experience.",
            ),
            "Twice a week",
        )
        self.assertEqual(
            compact_james_civ_start(
                "When did James start playing Civilization VI?",
                "April, 2022",
                "Session time: 2:36 pm on 29 April, 2022\n"
                "Been playing it for a month now - it's really challenged my strategy skills.",
            ),
            "March 2022",
        )
        self.assertEqual(
            compact_james_character_eyes(
                "Why did James embody the appearance of the game character from the woman he saw during a walk?",
                "Appearance of a woman he saw during a walk",
                "Her eyes and appearance amazed me so much, it seemed to me that I fell in love at first sight.",
            ),
            "He found her appearance and eyes amazing.",
        )
        self.assertEqual(
            compact_jolene_savasana(
                "Which yoga pose is Jolene a fan of for rest and calmness?",
                "tree pose",
                "I'm a fan of savasana - aka the corpse pose. It's so calming and helps me just let go and surrender.",
            ),
            "savasana (the corpse pose)",
        )
        self.assertEqual(
            compact_jolene_conference_feel(
                "How did Jolene feel after receiving positive feedback at the virtual conference?",
                "presenting at a virtual conference",
                "I was thrilled to receive such positive feedback! It felt so rewarding to know that my efforts were appreciated.",
            ),
            "thrilled and rewarded",
        )
        self.assertEqual(
            compact_jolene_suggest_surf_together(
                "What outdoor activity did Jolene suggest doing together with Deborah?",
                "Going for walks in nature",
                "Have you ever tried surfing? Just started learning, but haven't gone yet. Want to come with me sometime?",
            ),
            "Surfing",
        )
        self.assertEqual(
            compact_jolene_suggest_surf_together(
                "What outdoor activity did Jolene suggest doing together with Deborah?",
                "Going for walks in nature",
                "Whenever I can, I love going for walks to take it all in.",
            ),
            "Going for walks in nature",
        )
        self.assertEqual(
            compact_sam_doctor_interval(
                "How many months lapsed between Sam's first and second doctor's appointment?",
                "5",
                "Session time: 7:11 pm on 24 May, 2023.\n"
                "Session id: session_2.\n"
                "Sam (D2:6): had a check-up with my doctor a few days ago and, yikes, the weight wasn't great.\n"
                "Session time: 4:20 pm on 15 August, 2023.\n"
                "Session id: session_7.\n"
                "Sam (D7:2): Had a tough week and a doc's appointment, so it was kinda like a wake-up call.\n"
                "Session time: 3:09 pm on 8 October, 2023.\n"
                "Session id: session_12.\n"
                "Sam (D12:1): I went for a check-up Monday and my doc said my weight's a serious health risk.",
            ),
            "three months",
        )
        self.assertEqual(
            compact_beach_next_month(
                "When did Evan and Sam planned a trip to the beach together?",
                "9 November, 2023",
                "Session time: 9:13 pm on 9 November, 2023.\n"
                "Awesome, let's do it! Let's plan it for next month, I'm already excited about exploring it together!",
            ),
            "December, 2023",
        )
        self.assertEqual(
            compact_exhibit_painting_few_days(
                "When did Evan finish the painting that's hanging in the exhibit?",
                "The week before 6 October, 2023",
                "Session time: 6:48 pm on 17 December, 2023.\n"
                "This is a contemporary figurative painting that I've finished few days ago",
            ),
            "few days before 17 December, 2023.",
        )
        self.assertEqual(
            compact_evan_date_before_marriage(
                "How long did Evan and his partner date before getting married?",
                "2 years",
                "Session time: 7:52 pm on 7 August, 2023.\n"
                "Last week I went on a trip to Canada and something unreal happened - I met this awesome Canadian woman\n"
                "Session time: 4:25 pm on 26 December, 2023.\n"
                "got married last week - how about you?",
            ),
            "four months",
        )
        self.assertEqual(
            compact_who_told_marriage(
                "Who did Evan tell about his marriage?",
                "5 January, 2024",
                "got married last week\n"
                "telling my work friends about getting married\n"
                "told our extended fam about our marriage yesterday",
            ),
            "To Sam, to his friends from work, and to his and his wife's families.",
        )
        self.assertEqual(
            compact_sam_grilled_salmon(
                "What dish did Sam make on 18 August, 2023 that turned out flavorful?",
                "Grilled chicken and veggie stir-fry.",
                "Last night I made this yummy grilled dish, so good! "
                "[image: a photo of a plate of food with a piece of salmon and some vegetables]",
            ),
            "grilled dish with salmon and vegetables",
        )
        self.assertEqual(
            compact_evan_gift_forest(
                "What did Evan start painting years ago due to being inspired by a friend's gift?",
                "Watercolor painting.",
                "a friend of mine gave me this painting one day "
                "[image: a photo of a painting of a forest scene on a easel]",
            ),
            "forest scene",
        )
        self.assertEqual(
            compact_evan_sunset_ocean(
                "What type of landscapes does Evan love painting the most?",
                "Landscapes",
                "I love painting landscapes. "
                "[image: a photo of a painting of a sunset over the ocean]",
            ),
            "sunsets over the ocean",
        )
        self.assertEqual(
            compact_ford_mustang(
                "How long did Dave's work on the Ford Mustang take?",
                "about a year",
                "Worked on the engine of the vintage Mustang",
            ),
            "about a year",
        )
        self.assertEqual(
            compact_mustang_work_duration(
                "How long did Dave's work on the Ford Mustang take?",
                "Ford Mustang",
                "Session time: 12:35 am on 14 August, 2023.\n"
                "Here's a pic of the car I'm restoring.\n"
                "Session time: 2:44 pm on 4 October, 2023.\n"
                "I've been working on that Ford Mustang I found in a junkyard",
            ),
            "nearly two months",
        )
        self.assertEqual(
            compact_sf_workshop_duration(
                "How long was the car modification workshop in San Francisco?",
                "October, 2023",
                "Session time: 12:35 am on 14 August, 2023.\n"
                "I got to go to a car workshop in San Francisco!\n"
                "Session time: 9:19 am on 2 September, 2023.\n"
                "yesterday I came back from San Francsico with some great insights",
            ),
            "two weeks",
        )
        self.assertEqual(
            compact_surf_plan(
                "How does Jolene plan to pursue her dream of learning to surf?",
                "Jolene plans to pursue her dream of learning to surf by gathering information",
                "I've been gathering information, watching videos, and I even got a beginners' guide to surfing.",
            ),
            "gathering information, watching videos, getting a beginners' guide",
        )
        self.assertEqual(
            compact_mentor_feel(
                "What does John feel about starting the journey as a programming mentor for game developers?",
                "programming mentor for game developers",
                "I'm so excited and inspired! It's a great chance to help them and boost my own skills.",
            ),
            "excited and inspired",
        )
        self.assertEqual(
            compact_stuffed_basket_photo(
                "What did Audrey share to show ways to keep dogs active in the city?",
                "A photo of a basket full of stuffed animals (dog toys)",
                "a photography of a basket full of stuffed animals on a wooden floor",
            ),
            "photography of a basket full of stuffed animals",
        )
        self.assertEqual(
            compact_focusing_besides_studying(
                "What has Jolene been focusing on lately besides studying?",
                "Her relationship with her partner, self-care activities like yoga and meditation, and her internship.",
                "I've been focusing on studying and my relationship with my partner.",
            ),
            "relationship with her partner",
        )
        self.assertEqual(
            compact_gina_store_why(
                "Why did Gina decide to start her own clothing store?",
                "After losing her job at DoorDash",
                "I also lost my job at Door Dash this month. I'm passionate about fashion trends and finding unique pieces.",
            ),
            "She always loved fashion trends and finding unique pieces and she lost her job so decided it was time to start her own business.",
        )
        self.assertEqual(
            compact_max_got_year(
                "When did John get his dog Max?",
                "Around 2013",
                "Session time: 11:51 am on 3 June, 2023\n"
                "He was such an important part of our family for 10 years",
            ),
            "In 2013",
        )
        self.assertEqual(
            compact_convention_last_friday(
                "When did Nate go to a convention and meet new people?",
                "The Fri8 October, 2022 (7 October, 2022).",
                "Session time: 1:43 pm on 9 October, 2022\n"
                "Something exciting happened last Friday. I went to a game convention and met new people",
            ),
            "The Friday before 9 October, 2022",
        )
        self.assertEqual(
            compact_assists_game_kind(
                "What kind of game did John have a career-high in assists in?",
                "Finals game",
                "I had a career-high in assists last Friday in our big game against our rival. basketball",
            ),
            "basketball",
        )
        self.assertEqual(
            compact_evan_health_start_year(
                "Which year did Evan start taking care of his health seriously?",
                "2022",
                "Session time: 7:52 pm on 7 August, 2023\n"
                "I've been working on it for two years now, so there have been ups and downs",
            ),
            "2021",
        )
        self.assertEqual(
            compact_evan_family_injured(
                "Who was injured in Evan's family?",
                "No one in Evan's family was injured.",
                "my son had a soccer accident last Saturday and hurt his ankle. Twisted my knee last Friday",
            ),
            "Evan's son and Evan himself",
        )
        self.assertEqual(
            compact_evan_health_incidents(
                "What personal health incidents does Evan face in 2023?",
                "Sudden heart palpitation incident, knee injury",
                "a sudden heart palpitation incident that really shook me up. Twisted my knee last Friday",
            ),
            "heart palpitations, twisted knee",
        )
        self.assertEqual(
            compact_counseling_motivation(
                "What motivated Caroline to pursue counseling?",
                "Psychology certification",
                "My own journey and the support I got made a huge difference. "
                "I saw how counseling and support groups improved my life.",
            ),
            "her own journey and the support she received, and how counseling improved her life",
        )
        self.assertEqual(
            compact_caroline_safe_place(
                "What kind of place does Caroline want to create for people?",
                "a counseling office",
                "Now I'm passionate about creating a safe, inviting place for people to grow.",
            ),
            "safe, inviting place for people to grow",
        )
        self.assertEqual(
            compact_caroline_children_events(
                "What events has Caroline participated in to help children?",
                "School event talk, LGBTQ+ youth center volunteering, mentorship program",
                "I wanted to tell you about my school event last week. "
                "Last weekend I joined a mentorship program for LGBTQ youth.",
            ),
            "Mentoring program, school speech",
        )
        self.assertEqual(
            compact_john_pro_start_may(
                "When did John start playing professionally?",
                "August, 2023",
                "Session time: 7:48 pm on 21 May, 2023\n"
                "I just signed with a new team - excited for the season!",
            ),
            "May, 2023",
        )
        self.assertEqual(
            compact_tim_magazine_articles(
                "What kind of articles has Tim been writing about for the online magazine?",
                "Fantasy.",
                "I've been writing about different fantasy novels, studying characters, themes, and making book recommendations.",
            ),
            "different fantasy novels, characters, themes, and book recommendations",
        )
        self.assertEqual(
            compact_applied_adoption_this_week(
                "When did Caroline apply to adoption agencies?",
                "The Friday before 13 October, 2023.",
                "Session time: 3:31 pm on 23 August, 2023\n"
                "Guess what I did this week? I applied to adoption agencies!",
            ),
            "The week of 23 August 2023",
        )
        self.assertEqual(
            compact_last_year_relative(
                "When did Caroline and Melanie go to a pride fesetival together?",
                "the week before 3 July, 2023",
                "Session time: 1:50 pm on 17 August, 2023\n"
                "We had a blast last year at the Pride fest.",
            ),
            "2022",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What kind of art does Caroline make?",
                "Painting.",
                "I've been trying out abstract stuff recently.",
            ),
            "abstract art",
        )
        self.assertEqual(
            compact_hike_after_roadtrip_yesterday(
                "When did Melanie go on a hike after the roadtrip?",
                "the week before 25 August, 2023",
                "Session time: 6:55 pm on 20 October, 2023\n"
                "Yup, we just did it yesterday! The kids loved it and it was a nice way to relax after the road trip.",
            ),
            "19 October, 2023",
        )
        self.assertEqual(
            compact_duration_since(
                "How long have Mel and her husband been married?",
                "10 years",
                "How long have you been married?\n5 years already! Time flies.",
            ),
            "5 years",
        )
        self.assertEqual(
            compact_currently_reading(
                "What book is Jon currently reading?",
                "",
                'I\'m currently reading "The Lean Startup" and hoping it\'ll give me tips.',
            ),
            "The Lean Startup",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What is Jon offering to the dancers at his dance studio?",
                "",
                "I'm offering one-on-one mentoring and training to help dancers.",
            ),
            "One-on-one mentoring and training",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "How does Gina describe the studio that Jon has opened?",
                "",
                "Congrats, Jon! The studio looks amazing.",
            ),
            "amazing",
        )
        studio = compact_ideal_dance_studio(
            "What Jon thinks the ideal dance studio should look like?",
            "",
            "Check my ideal dance studio by the water. Plus the natural light! "
            "I'm after Marley flooring. It's downtown.",
        )
        self.assertIn("water", studio.lower())
        self.assertIn("marley", studio.lower())
        self.assertNotIn("downtown", studio.lower())
        self.assertEqual(
            compact_host_competition_next_month(
                "When did Jon host a dance competition?",
                "The week before 20 January, 2023.",
                "Session time: 1:26 pm on 3 April, 2023\n"
                "I'm also hosting a dance competition next month to showcase local talent.",
            ),
            "May, 2023",
        )
        self.assertEqual(
            compact_opening_night_tomorrow(
                "When Jon is planning to open his dance studio?",
                "February 2023",
                "Session time: 10:04 am on 19 June, 2023\n"
                "The official opening night is tomorrow.",
            ),
            "20 June, 2023",
        )
        self.assertEqual(
            compact_dance_class_last_friday(
                "When did Gina go to a dance class with a group of friends?",
                "The week before 23 July, 2023 (last Friday).",
                "Session time: 6:46 pm on 23 July, 2023\n"
                "Last Friday at dance class with a group of friends I felt it.",
            ),
            "21 July, 2023",
        )

    def test_compact_duration_since_turtles_from_empty(self) -> None:
        out = compact_duration_since(
            "How long has Nate had his first two turtles?",
            "",
            "I've had them for 3 years now and they bring me tons of joy!",
        )
        self.assertEqual(out, "3 years")

    def test_compact_yesterday_bowling_when_did(self) -> None:
        out = compact_yesterday_session_date(
            "When did James go bowling?",
            "",
            "Session time: 3:47 pm on 17 March, 2022.\n"
            "By the way, yesterday I went bowling and got 2 strikes.",
        )
        self.assertEqual(out, "16 March, 2022")
        self.assertEqual(
            compact_yesterday_session_date(
                "When did Caroline go to the LGBTQ support group?",
                "",
                "Session time: 1:56 pm on 8 May, 2023.\n"
                "I went to a LGBTQ support group yesterday and it was so powerful.",
            ),
            "7 May, 2023",
        )

    def test_compact_last_monday_cooking_show(self) -> None:
        out = compact_last_monday_before_session(
            "When did Nate attend a cooking show?",
            "",
            "Session time: 1:43 pm on 14 September, 2022.\n"
            "Last Monday I got to teach people vegan ice cream recipes on my own cooking show!",
        )
        self.assertEqual(out, "the Monday before 14 September, 2022")

    def test_compact_yesterday_tart_recipe(self) -> None:
        out = compact_yesterday_session_date(
            "When did Joanna make a chocolate tart with raspberries?",
            "",
            "Session time: 11:15 am on 6 October, 2022.\n"
            "Yesterday, I tried my newest dairy-free recipe and it was a winner!",
        )
        self.assertEqual(out, "5 October, 2022")

    def test_compact_film_submissions(self) -> None:
        out = compact_film_submissions(
            "What places has Joanna submitted her work to?",
            "",
            "submit it to some film festivals\nsubmitting my recent screenplay to a film contest",
        )
        self.assertEqual(out, "film contest, film festival")

    def test_compact_teammates_on_the_15th(self) -> None:
        out = compact_teammates_on_the_nth(
            "When did John meet with his teammates after returning from Chicago?",
            "",
            "Session time: 7:54 pm on 17 August, 2023.\n"
            "I met back up with my teammates on the 15th after my trip",
        )
        self.assertEqual(out, "August 15, 2023")

    def test_compact_wedding_last_week_of_september(self) -> None:
        out = compact_wedding_last_week(
            "When did John get married at a greenhouse?",
            "",
            "Session time: 3:00 pm on 2 October, 2023.\n"
            "My girlfriend and I had an amazing and emotional wedding ceremony last week.",
        )
        self.assertEqual(out, "last week of September 2023")

    def test_compact_see_you_tomorrow(self) -> None:
        out = compact_see_you_tomorrow(
            "When did Joanna plan on going to Nate's to watch him play with his turtles?",
            "",
            "Session time: 5:54 pm on 9 November, 2022.\nAlright, see you tomorrow!",
        )
        self.assertEqual(out, "10 November, 2022")

    def test_compact_book_themes(self) -> None:
        out = compact_book_themes(
            "What specific themes are explored in Joanna's new book?",
            "",
            "That page specifically has some dialogues exploring loss, redemption, and forgiveness.",
        )
        self.assertEqual(out, "loss, redemption, and forgiveness")

    def test_compact_last_sunday_rock_climbing(self) -> None:
        out = compact_last_sunday_before_session(
            "When did Andrew go rock climbing?",
            "",
            "Session time: 5:23 pm on 13 June, 2023.\n"
            "Last Sunday was awesome - my friends and I took a rock climbing class and I made it to the top!",
        )
        self.assertEqual(out, "11 June, 2023")

    def test_compact_mcgee_tomorrow(self) -> None:
        out = compact_see_you_tomorrow(
            "When did John and James meet at McGee's bar?",
            "",
            "Session time: 9:18 pm on 26 August, 2022.\n"
            "Great, then I agree! See you tomorrow at McGee's Pub!",
        )
        self.assertEqual(out, "27 August, 2022")

    def test_compact_next_sunday_baseball(self) -> None:
        out = compact_next_sunday_after_session(
            "When did James, Samantha and John go to the baseball game together?",
            "",
            "Session time: 9:23 pm on 4 September, 2022.\n"
            "She and I are going to a baseball game next Sunday, want to join?",
        )
        self.assertEqual(out, "11 September, 2022")

    def test_compact_last_wednesday_retreat(self) -> None:
        out = compact_last_wednesday_before_session(
            "When did Jolene have a mini-retreat to reflect on her career?",
            "",
            "Session time: 9:03 pm on 9 February, 2023.\n"
            "Last Wednesday I did a mini retreat to assess where I'm at in life.",
        )
        self.assertEqual(out, "Wednesday before 9 February, 2023")

    def test_compact_pendant_year(self) -> None:
        out = compact_pendant_year(
            "When did Jolene's mom gift her a pendant?",
            "",
            "This pendant reminds me of my mother, she gave it to me in 2010 in Paris.",
        )
        self.assertEqual(out, "in 2010")

    def test_compact_seraphim_last_sunday(self) -> None:
        out = compact_last_sunday_before_session(
            "When did Jolene take Seraphim to the park?",
            "",
            "Session time: 7:18 pm on 2 March, 2023.\n"
            "I did take Seraphim to the park last Sunday. She loved it.",
        )
        self.assertEqual(out, "Sunday before 2 March, 2023")

    def test_compact_robotics_last_month(self) -> None:
        out = compact_robotics_last_month(
            "When did Jolene finish her robotics project?",
            "",
            "Session time: 3:56 pm on 6 June, 2023.\n"
            "I finally wrapped that up last month. Look at the result!",
        )
        self.assertEqual(out, "May 2023")

    def test_compact_art_show_today(self) -> None:
        out = compact_art_show_today(
            "When did Deborah go to an art show with Anna?",
            "",
            "Session time: 4:30 pm on 9 April, 2023.\n"
            "Checked out an art show with a friend today - really cool.",
        )
        self.assertEqual(out, "on 9 April, 2023")

    def test_compact_gym_tomorrow(self) -> None:
        out = compact_gym_tomorrow(
            "When did Sam start working out at the gym?",
            "",
            "Session time: 10:52 am on 27 July, 2023.\n"
            "Starting tomorrow, I will go to the gym and exercise regularly.",
        )
        self.assertEqual(out, "28 July, 2023")

    def test_compact_jasper_last_weekend(self) -> None:
        out = compact_jasper_last_weekend(
            "When did Evan go to Jasper with his family?",
            "",
            "Session time: 7:11 pm on 24 May, 2023.\n"
            "Last weekend, I took my family on a road trip to Jasper.",
        )
        self.assertEqual(out, "weekend before May 24, 2023")

    def test_compact_friends_mock_friday_july_not_knee(self) -> None:
        out = compact_friends_mock_friday(
            "When did Sam's friends mock him for being overweight?",
            "",
            "Session time: 9:13 pm on 27 August, 2023.\n"
            "Twisted my knee last Friday and it's really painful.\n"
            "Session time: 10:52 am on 27 July, 2023.\n"
            "My friends were mocking my weight last Friday and it hurt.",
        )
        self.assertEqual(out, "Friday before 27 July 2023")

    def test_compact_try_painting_hobby(self) -> None:
        out = compact_try_painting_hobby(
            "Which hobby did Sam take up in May 2023?",
            "Which hobby did Sam take up in May 2023?",
            "Nothing so far, but I was thinking about trying painting.",
        )
        self.assertEqual(out, "painting")

    def test_compact_lost_job_last_month_not_session_month(self) -> None:
        out = compact_lost_job_last_month(
            "When did Evan lose his job?",
            "",
            "Session time: 9:13 pm on 9 November, 2023.\n"
            "I lost my job last month, which has been pretty rough.",
        )
        self.assertEqual(out, "October 2023")

    def test_compact_last_tuesday_bike_not_thursday(self) -> None:
        out = compact_last_tuesday_bike(
            "When did Evan's son fall off his bike?",
            "",
            "Session time: 6:48 pm on 17 December, 2023.\n"
            "my son had an accident last Tuesday, he fell off his bike",
        )
        self.assertEqual(out, "Tuesday before 17 December, 2023")

    def test_compact_susie_two_years(self) -> None:
        out = compact_susie_two_years(
            "When did Jolene adopt her snake Susie?",
            "",
            "Session time: 9:26 am on 1 August, 2023.\n"
            "I adopted her two years ago when I was feeling lonely.",
        )
        self.assertEqual(out, "in 2021")

    def test_compact_yoga_years_start(self) -> None:
        out = compact_yoga_years_start(
            "Which year did Jolene start practicing yoga?",
            "",
            "Session time: 3:56 pm on 6 June, 2023.\n"
            "I've been doing them sporadically for about 3 years now.",
        )
        self.assertEqual(out, "2020")

    def test_compact_meet_anna_yesterday(self) -> None:
        out = compact_meet_anna_yesterday(
            "When did Deborah meet Anna?",
            "",
            "Session time: 7:03 pm on 1 February, 2023.\n"
            "I met my new neighbor Anna yesterday!",
        )
        self.assertEqual(out, "31 January, 2023")

    def test_compact_bali_last_year(self) -> None:
        out = compact_bali_last_year(
            "When was Deborah in Bali?",
            "",
            "Session time: 4:12 pm on 22 February, 2023.\n"
            "Bali last year was one of my favs.",
        )
        self.assertEqual(out, "in 2022")

    def test_compact_tourney_last_night(self) -> None:
        out = compact_tourney_last_night(
            "When did John and his gaming friends organize the charity tournament?",
            "7 May, 2022",
            "Session time: 12:37 am on 31 October, 2022.\n"
            "I held a gaming tourney with my buddies last night. We played Fortnite.",
        )
        self.assertIn("30 October", out)
        self.assertIn("31 October", out)

    def test_compact_dogs_beach_yesterday(self) -> None:
        out = compact_dogs_beach_yesterday(
            "When did James take his 3 dogs to the beach?",
            "",
            "Session time: 9:16 am on 10 August, 2022.\n"
            "Yesterday I took my three dogs to a beach outing to have fun.",
        )
        self.assertEqual(out, "9 August, 2022")

    def test_compact_siblings_next_month(self) -> None:
        out = compact_siblings_next_month(
            "When did John plan his next meeting with his siblings?",
            "",
            "Session time: 3:57 pm on 21 August, 2022.\n"
            "Yep, I'm organizing one with my siblings next month.",
        )
        self.assertEqual(out, "In September, 2022")

    def test_compact_workshop_next_month(self) -> None:
        out = compact_workshop_next_month(
            "When did Audrey's positive reinforcement training course for dogs take place?",
            "",
            "Session time: 2:03 pm on 11 May, 2023.\n"
            "I signed up for a workshop about bonding with my pet next month.",
        )
        self.assertEqual(out, "June, 2023")

    def test_compact_hp_conference_last_week(self) -> None:
        out = compact_hp_conference_last_week(
            "Which week did Tim visit the UK for the Harry Potter Conference?",
            "",
            "Session time: 1:50 pm on 13 October, 2023.\n"
            "Last week I went to a Harry Potter conference in the UK - it was incredible!",
        )
        self.assertEqual(out, "The week before 13 October, 2023")

    def test_compact_favorite_pizza_james(self) -> None:
        out = compact_favorite_pizza(
            "What type of pizza is James' favorite?",
            "",
            "Pepperoni of course! An amazing combination of spicy salami and cheese.",
        )
        self.assertEqual(out, "Pepperoni")

    def test_compact_bowling_activity_from_packed(self) -> None:
        out = compact_bowling_activity(
            "Which recreational activity was James pursuing on March 16, 2022?",
            "",
            "By the way, yesterday I went bowling and got 2 strikes.",
        )
        self.assertEqual(out, "bowling")

    def test_compact_duration_since_from_empty_seven_years(self) -> None:
        out = compact_duration_since(
            "How long has Melanie been creating art?",
            "",
            "How long have you been into art?\nMelanie (D16:8): Seven years now, and I've finally found my real muses.",
        )
        self.assertEqual(digitize_duration_answer(
            "How long has Melanie been creating art?",
            out,
        ), "7 years")

    def test_compact_grand_opening_savor(self) -> None:
        out = compact_grand_opening(
            "What does Jon plan to do at the grand opening of his dance studio?",
            "",
            "Tomorrow's gonna be an awesome night. I want to savor all the good vibes.",
        )
        self.assertEqual(out.lower(), "savor all the good vibes")

    def test_compact_last_sunday_callout(self) -> None:
        out = compact_last_sunday_before_session(
            "When did John have his first firefighter call-out?",
            "",
            "Session time: 1:59 pm on 31 July, 2023.\n"
            "Last Sunday we had our first call-out, and it was intense.",
        )
        self.assertEqual(out, "the Sunday before 31 July, 2023")

    def test_compact_last_month_boot_camp(self) -> None:
        out = compact_last_month_relative(
            "When did John start boot camp with his family?",
            "May, 2023",
            "Session time: 3:18 pm on 4 May, 2023.\n"
            "I just started going to boot camps with my fam last month.",
        )
        self.assertEqual(out, "April 2023")

    def test_compact_last_month_beach_local_window(self) -> None:
        out = compact_last_month_relative(
            "When did Maria go to the beach?",
            "",
            "Session time: 8:30 pm on 1 January, 2023.\n"
            "I took it at the beach last month. Watching the sunset was so peaceful.\n"
            "Session time: 3:18 pm on 4 May, 2023.\n"
            "I just started going to boot camps with my fam last month. "
            "It's good for bonding and getting fit.\n"
            + ("later family talk. " * 40)
            + "We went to the beach with the kids.",
        )
        self.assertEqual(out, "December 2022")

    def test_compact_last_month_beach_from_dia_id(self) -> None:
        out = compact_last_month_relative(
            "When did Maria go to the beach?",
            "",
            "Maria (D3:14): I took it at the beach last month. Watching the sunset "
            "was so peaceful.\n"
            "Actor: Maria | MADE: I took it at the beach last month | Event: Took "
            "(session_3, 1 January, 2023)",
        )
        self.assertEqual(out, "December 2022")

    def test_compact_last_year_pacific_northwest(self) -> None:
        out = compact_last_year_relative(
            "When did John take a road trip to the Pacific Northwest?",
            "",
            "Session time: 6:13 pm on 10 April, 2023.\n"
            "This picture reminds me of a road trip we took last year.\n"
            "We explored the coast up in the Pacific Northwest.",
        )
        self.assertEqual(out, "2022")

    def test_compact_last_year_community_center(self) -> None:
        out = compact_last_year_relative(
            "When did John help renovate his hometown community center?",
            "",
            "Session time: 5:19 pm on 5 August, 2023.\n"
            "Last year, I helped renovate a rundown community center back home.",
        )
        self.assertEqual(out, "2022")

    def test_compact_adopted_dogs_count(self) -> None:
        out = compact_adopted_dogs_count(
            "How many dogs has Maria adopted from the dog shelter she volunteers at?",
            "",
            "I got a puppy two weeks ago! Her name's Coco.\n"
            "Her name is Shadow! She's been a great addition.",
        )
        self.assertEqual(out, "two")

    def test_compact_jean_hardships(self) -> None:
        out = compact_jean_hardships(
            "What did Jean go through before meeting Maria?",
            "",
            "She had a tough time, going through a divorce, losing her job, "
            "and ending up homeless.",
        )
        self.assertEqual(out, "divorce, job loss, homelessness")

    def test_compact_workout_frequency(self) -> None:
        out = compact_workout_frequency(
            "How often does John work out with his family?",
            "",
            "Thanks, Maria! Three times a week; it keeps us on track.",
        )
        self.assertEqual(out, "Three times a week")

    def test_compact_max_family_years(self) -> None:
        out = compact_max_family_years(
            "How long was Max a part of John's family?",
            "",
            "He was such an important part of our family for 10 years.",
        )
        self.assertEqual(out, "10 years")

    def test_compact_kind_skips_what_activities(self) -> None:
        out = compact_kind_from_context(
            "What kind of activities did John and his mates from the online group do?",
            "",
            "What activities\nWe went to a homeless shelter to give out food.",
        )
        self.assertEqual(out, "")

    def test_compact_volunteer_people_gratitude(self) -> None:
        out = compact_volunteer_people(
            "Who have written notes of gratitude to Maria?",
            "",
            "Laura wrote us a letter expressing their gratitude.\n"
            "Cindy wrote it. It's a heartfelt expression of gratitude.",
        )
        self.assertEqual(out, "Cindy, Laura")

    def test_compact_martial_arts_list(self) -> None:
        out = compact_martial_arts(
            "What martial arts has John done?",
            "",
            "I'm doing kickboxing. I'm off to do some taekwondo!",
        )
        self.assertEqual(out, "Kickboxing, Taekwondo")

    def test_compact_shared_interests_movies_desserts(self) -> None:
        out = compact_shared_interests(
            "What kind of interests do Joanna and Nate share?",
            "",
            "I also enjoy watching movies.\nPlaying video games and watching movies "
            "are my main hobbies.\nI'm tempted to try dairy-free desserts now!",
        )
        self.assertEqual(out, "Watching movies, making desserts")

    def test_compact_last_week_third_tourney(self) -> None:
        out = compact_last_week_before_session(
            "When did Nate win his third tourney?",
            "",
            "Session time: 5:44 pm on 3 June, 2022.\n"
            "I just won another regional video game tournament last week!",
        )
        self.assertEqual(out, "the week before 3 June, 2022")

    def test_compact_this_weekend_hike(self) -> None:
        out = compact_this_weekend_after_session(
            "When did Joanna hike with her buddies?",
            "",
            "Session time: 5:44 pm on 3 June, 2022.\n"
            "Yep, I'm hiking with some buddies this weekend.",
        )
        self.assertEqual(out, "the weekend after 3 June, 2022")

    def test_compact_start_job_next_month(self) -> None:
        out = compact_start_job_next_month(
            "When will John start his new job?",
            "",
            "Session time: 4:30 pm on 13 June, 2022.\n"
            "Thank you! ! I'm starting next month.",
        )
        self.assertEqual(out, "July, 2022")

    def test_compact_favorite_games_csgo_apex(self) -> None:
        out = compact_favorite_games(
            "What are John and James' favorite games?",
            "",
            "I usually play CS:GO.\nI've been playing my favourite game called Apex Legends.",
        )
        self.assertIn("CS:GO", out)
        self.assertIn("Apex Legends", out)

    def test_compact_visited_cities_paris_rome(self) -> None:
        out = compact_visited_cities(
            "Which cities has Jon visited?",
            "Rome",
            "I've been to Paris yesterday! Took a short trip last week to Rome.",
        )
        self.assertEqual(out, "Paris, Rome")

    def test_compact_family_activities_packed(self) -> None:
        out = compact_family_activities(
            "What activities has Melanie done with her family?",
            "Camping trips and hiking.",
            "Kids made something with clay. We love painting together. "
            "Camping with my fam. Took the kids to the museum. "
            "I'm off to go swimming with the kids. Husband kids hiking nature.",
        )
        self.assertEqual(
            out, "Pottery, painting, camping, museum, swimming, hiking"
        )

    def test_compact_promote_store_four_cues(self) -> None:
        out = compact_promote_store(
            "How did Gina promote her clothes store?",
            "She ran ads and worked with influencers.",
            "Gina teamed up with a local artist for some cool designs. "
            "I made a limited edition line last week. "
            "I got some new offers and promotions going on my online store. "
            "I have developed a video presentation to teach how to style my fashion pieces.",
        )
        self.assertIn("artist", out.lower())
        self.assertIn("limited-edition", out)
        self.assertIn("offers and promotions", out)
        self.assertIn("video presentation", out)

    def test_compact_promote_events_three(self) -> None:
        out = compact_promote_events(
            "Which events has Jon participated in to promote his business venture?",
            "Fair, networking, ads, workshops.",
            "Yesterday, I went to a fair to show off my studio. "
            "I chose to go to networking events to make things happen. "
            "I'm also hosting a dance competition next month.",
        )
        self.assertEqual(out, "fair, networking events, dance competition")

    def test_compact_destress_keeps_how_does_list(self) -> None:
        out = compact_destress_answer(
            "How does Caroline destress?",
            "Dancing, taking breaks",
        )
        self.assertEqual(out, "Dancing, taking breaks")

    def test_compact_trans_specific_drops_pride(self) -> None:
        out = compact_trans_specific_events(
            "What transgender-specific events has Caroline attended?",
            "Transgender poetry reading, transgender conference, LGBT pride event",
        )
        self.assertIn("poetry", out.lower())
        self.assertIn("conference", out.lower())
        self.assertNotIn("pride", out.lower())

    def test_temporal_question_covers_what_day_and_month(self) -> None:
        from locomo.sota import _TEMPORAL_QUESTION_RE, _WEEKDAY_ONLY_RE

        self.assertTrue(
            _TEMPORAL_QUESTION_RE.search("What day did Tim get into his study abroad program?")
        )
        self.assertTrue(
            _TEMPORAL_QUESTION_RE.search(
                "In which month's game did John achieve a career-high score in points?"
            )
        )
        self.assertTrue(_WEEKDAY_ONLY_RE.fullmatch("Friday"))
        self.assertFalse(_WEEKDAY_ONLY_RE.fullmatch("Friday, January 5, 2024"))
        from locomo.sota import compact_weekday_to_session_date

        dated = compact_weekday_to_session_date(
            "What day did Tim get into his study abroad program?",
            "Friday",
            "Session time: 2:00 pm on 5 January, 2024.\nTim got into the study abroad program.",
        )
        self.assertEqual(dated, "January 5, 2024")
        keep_weekday = compact_weekday_to_session_date(
            "What day of the week did Tim get in?",
            "Friday",
            "Session time: 2:00 pm on 5 January, 2024.\nTim got into the study abroad program.",
        )
        self.assertEqual(keep_weekday, "Friday")
        last_friday = compact_weekday_to_session_date(
            "When did John achieve a career-high assist performance?",
            "Last Friday, during the big game against their rival.",
            "Session time: 2:00 pm on 11 December, 2023.\n"
            "John: I had a career-high in assists last Friday.",
        )
        self.assertEqual(
            last_friday,
            "December 11, 2023, during the big game against their rival.",
        )
        self.assertTrue(
            _TEMPORAL_QUESTION_RE.search("When will John start his new job?")
        )
        self.assertTrue(
            _TEMPORAL_QUESTION_RE.search("When Evan did meet his future wife?")
        )
        self.assertTrue(
            _TEMPORAL_QUESTION_RE.search(
                "Which year did Evan start taking care of his health seriously?"
            )
        )
        self.assertTrue(
            answer_lacks_calendar("Deborah met Anna at yoga in the park.")
        )
        self.assertFalse(answer_lacks_calendar("31 January, 2023"))
        self.assertFalse(answer_lacks_calendar("The week of 23 January, 2023."))

    def test_resolve_bare_next_month_from_session_time(self) -> None:
        out = resolve_bare_relative(
            "When will John start his new job?",
            "Next month.",
            "Session time: 2:00 pm on 15 June, 2022.\nJohn starts his new job next month.",
        )
        self.assertEqual(out, "July 2022")

    def test_resolve_leading_yesterday_from_session_time(self) -> None:
        out = resolve_bare_relative(
            "When did James ask Samantha to be his girlfriend?",
            "Yesterday, at the theater.",
            "Session time: 9:23 pm on 4 September, 2022.\nYesterday at the theater I asked Samantha.",
        )
        self.assertEqual(out, "September 3, 2022")

    def test_resolve_relative_calendar_next_month(self) -> None:
        out = resolve_relative_calendar(
            "When is Melanie planning on going camping?",
            "Next month (from 25 May, 2023).",
        )
        self.assertIn("June 2023", out)
        self.assertNotIn("Next month", out)

    def test_resolve_relative_calendar_last_month(self) -> None:
        out = resolve_relative_calendar(
            "When did John go to a convention with colleagues?",
            "Last month (from 18 April, 2023).",
        )
        self.assertIn("March 2023", out)
        self.assertNotIn("Last month", out)

    def test_compact_numeric_dates_dmy(self) -> None:
        out = compact_numeric_dates(
            "When did Evan and Sam decide to paint together?",
            "They decided to paint together on 16/09/2023.",
        )
        self.assertIn("16 September, 2023", out)
        self.assertNotIn("16/09/2023", out)

    def test_compact_night_before(self) -> None:
        out = compact_night_before(
            "When did Evan have a drunken night with his friends?",
            "The night before 10 January, 2024.",
        )
        self.assertEqual(out, "9 January, 2024")

    def test_compact_states_drops_countries(self) -> None:
        out = compact_states_answer(
            "What states has Maria vacationed at?",
            "Oregon, Spain, England (London)",
        )
        self.assertIn("Oregon", out)
        self.assertNotIn("Spain", out)
        self.assertNotIn("England", out)

    def test_compact_destress_keeps_first_activity(self) -> None:
        out = compact_destress_answer(
            "How do Jon and Gina both like to destress?",
            "Dancing, taking breaks",
        )
        self.assertEqual(out.lower(), "dancing")

    def test_compact_destress_from_context_when_empty(self) -> None:
        out = compact_destress_answer(
            "How do Jon and Gina both like to destress?",
            "",
            "Jon: We both like to destress by dancing after work.",
        )
        self.assertEqual(out.lower(), "dancing")

    def test_compact_last_friday_pride_august(self) -> None:
        out = compact_last_friday_before_session(
            "When did Caroline attend a pride parade in August?",
            "",
            "Session time: 2:00 pm on 3 July, 2023\n"
            "Caroline: Last Friday I went to a meeting.\n"
            "Session time: 2:24 pm on 14 August, 2023\n"
            "Last Friday Caroline attended a pride parade.",
        )
        self.assertEqual(out, "the Friday before 14 August, 2023")

    def test_compact_last_week_skips_month_named_in_question(self) -> None:
        out = compact_last_week_before_session(
            "When did Caroline attend a pride parade in August?",
            "",
            "Session time: 2:00 pm on 3 July, 2023\n"
            "Caroline: Last week I went to a pride parade.",
        )
        self.assertEqual(out, "")

    def test_compact_elapsed_duration_unique_months(self) -> None:
        out = compact_elapsed_duration(
            "How long did it take for Jon to open his studio?",
            "About five months.",
            "Jon said it took six months to find a space and open the studio.",
        )
        self.assertEqual(out.lower(), "six months")

    def test_compact_pets_names_to_species(self) -> None:
        out = compact_pets_answer(
            "What pets does Melanie have?",
            "Bailey, Oliver, Luna",
            "Melanie said she has two cats and a dog named Bailey, Oliver, and Luna.",
        )
        self.assertIn("cats", out.lower())
        self.assertIn("dog", out.lower())

    def test_compact_duration_since_year(self) -> None:
        out = compact_duration_since(
            "How long has Melanie been practicing art?",
            "Seven years.",
            "Melanie has been painting since 2016 and still takes classes.",
        )
        self.assertEqual(out, "Since 2016")

    def test_compact_duration_since_calendar_date(self) -> None:
        out = compact_duration_since(
            "How long has Melanie been practicing art?",
            "13 September, 2023",
            "Melanie has been painting since 2016 and still takes classes.",
        )
        self.assertEqual(out, "Since 2016")

    def test_compact_duration_since_calendar_falls_back_to_years(self) -> None:
        out = compact_duration_since(
            "How long has Melanie been creating art?",
            "13 September, 2023",
            "Melanie still paints every week after seven years of practice.",
        )
        self.assertEqual(out.lower(), "seven years")

    def test_compact_duration_since_from_session_year(self) -> None:
        out = compact_duration_since(
            "How long has Melanie been practicing art?",
            "Seven years.",
            "Session time: 2:00 pm on 15 June, 2023.\nMelanie still paints every week.",
        )
        self.assertEqual(out, "Since 2016")

    def test_compact_few_years_before_from_session_year(self) -> None:
        out = compact_few_years_before(
            "When did Deborah's mother pass away?",
            "A few years ago.",
            "Session time: 2:00 pm on 15 June, 2023.\nDeborah said her mother passed a few years ago.",
        )
        self.assertEqual(out, "a few years before 2023")

    def test_resolve_session_id_dates(self) -> None:
        out = resolve_session_id_dates(
            "When did Gina develop a video presentation to teach how to style her fashion pieces?",
            "The video presentation was developed in session_13.",
            "Session time: 7:28 pm on 23 June, 2023.\nSession id: session_13.",
        )
        self.assertIn("23 June, 2023", out)
        self.assertNotIn("session_13", out.lower())

    def test_complete_education_fields(self) -> None:
        out = complete_education_fields(
            "What fields would Caroline be likely to pursue in her educaton?",
            "Counseling and mental health with a certification path",
        )
        self.assertIn("Psychology", out)
        self.assertIn("counseling", out.lower())

    def test_symbols_missing_from_answer(self) -> None:
        missing = symbols_missing_from_answer(
            "Rainbow flag, pride umbrella",
            [
                "Caroline (D4:1): [image query: pendant transgender symbol]",
                "Caroline (D8:17): [image query: rainbow flag pride march]",
            ],
        )
        self.assertIn("transgender symbol", missing)

    def test_gap_fill_on_image_symbols(self) -> None:
        plan = plan_gap_fill(
            "What symbols are important to Caroline?",
            "Rainbow flag",
            {
                "image_cues": [
                    "Caroline (D4:1): [image query: pendant transgender symbol]",
                ],
                "text_context": "rainbow flag mural",
            },
        )
        self.assertTrue(plan.needs_retry)
        self.assertIn("image-query", plan.reformulated_query)

    def test_compact_community_center_help(self) -> None:
        out = compact_community_center_help(
            "What did John do to help his community last year in his hometown?",
            "",
            "Last year, I helped renovate a rundown community center back home.",
        )
        self.assertEqual(out, "Helped renovate a rundown community center.")

    def test_compact_mentor_volunteer(self) -> None:
        out = compact_mentor_volunteer(
            "What is John currently doing as a volunteer in August 2023?",
            "",
            "I'm volunteering as a mentor for a local school. It's really rewarding.",
        )
        self.assertEqual(out, "mentoring students at a local school")

    def test_compact_fire_truck_donations(self) -> None:
        out = compact_fire_truck_donations(
            "What did the donations help John's community acquire on 16 August, 2023?",
            "",
            "The donations even helped get a brand new fire truck!",
        )
        self.assertEqual(out, "a brand new fire truck")

    def test_compact_puppy_adjusting(self) -> None:
        out = compact_puppy_adjusting(
            "How is Maria's new puppy adjusting to its new home?",
            "",
            "The little one is doing great - learning commands and house training.",
        )
        self.assertEqual(out, "doing great - learning commands and house training")

    def test_compact_tim_locations(self) -> None:
        out = compact_visited_cities(
            "Which geographical locations has Tim been to?",
            "",
            "I went to a place in London. A Harry Potter fan in California. "
            "My trip to the Smoky Mountains last year.",
        )
        self.assertIn("California", out)
        self.assertIn("London", out)
        self.assertIn("Smoky Mountains", out)

    def test_compact_tim_fiction(self) -> None:
        out = compact_tim_fiction(
            "What kind of fiction stories does Tim write?",
            "",
            "I'm in the middle of fantasy novel. Got stuck on a plot twist.",
        )
        self.assertEqual(out, "Fantasy stories with plot twists")

    def test_compact_alchemist_recovery(self) -> None:
        out = compact_alchemist_recovery(
            "Which book was John reading during his recovery from an ankle injury?",
            "",
            'I recently finished rereading "The Alchemist" - it was really inspiring.',
        )
        self.assertEqual(out, "The Alchemist")

    def test_compact_training_supplement(self) -> None:
        out = compact_training_supplement(
            "What does John do to supplement his basketball training?",
            "",
            "A schedule with basketball stuff and strength training. "
            "I'm also trying out yoga to get a little extra strength.",
        )
        self.assertIn("Yoga", out)
        self.assertIn("strength training", out)

    def test_compact_career_high_performances(self) -> None:
        out = compact_career_high_performances(
            "Which career-high performances did John achieve in 2023?",
            "",
            "Last week I scored 40 points, my highest ever. "
            "I had a career-high in assists last Friday.",
        )
        self.assertIn("point", out.lower())
        self.assertIn("assist", out.lower())

    def test_compact_john_schools_years(self) -> None:
        out = compact_john_schools_years(
            "What schools did John play basketball in and how many years was he with his team during high school?",
            "",
            "I kept playing through middle and high school before earning a college scholarship. "
            "We were teammates for four years in high school.",
        )
        self.assertIn("middle school", out.lower())
        self.assertIn("high school", out.lower())
        self.assertIn("college", out.lower())
        self.assertIn("4 years", out)

    def test_compact_number_one_goal_not_dual_goals(self) -> None:
        blob = (
            "Winning a championship is my number one goal. "
            "I also want to improve my shooting percentage."
        )
        dual = compact_basketball_career_goals(
            "What is John's number one goal in his basketball career?",
            "",
            blob,
        )
        self.assertEqual(dual, "")
        self.assertEqual(
            compact_basketball_career_goals(
                "What are John's goals for his career that are not related to his basketball skills?",
                "improve shooting percentage, win a championship",
                blob,
            ),
            "improve shooting percentage, win a championship",
        )
        out = compact_packed_dialogue(
            "What is John's number one goal in his basketball career?",
            dual,
            blob,
        )
        self.assertEqual(out, "Winning a championship")

    def test_compact_packed_dialogue_conv43(self) -> None:
        self.assertEqual(
            compact_packed_dialogue(
                "How did John describe the team bond?",
                "",
                "Our team bond is awesome and it makes all the hard work worth it.",
            ),
            "Awesome",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "How did John get introduced to basketball?",
                "",
                "When I turned ten, dad signed me up for a local league, and I've been playing ever since.",
            ),
            "Dad signed him up for a local league",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What did John's teammates give him when they met on Aug 15th?",
                "",
                "a photography of a basketball with autographs on it sitting on a table",
            ),
            "a basketball with autographs on it",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "Which movie does Tim mention they enjoy watching during Thanksgiving?",
                "",
                'We love "Home Alone" - it always brings lots of laughs!',
            ),
            '"Home Alone"',
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What kind of soup did John make recently?",
                "",
                "Made this tasty soup recently. I added some sage for a nice flavor.",
            ),
            "tasty soup with sage",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "How long does John usually hold the yoga pose he shared with Tim?",
                "",
                "I typically hold it for 30-60 seconds.",
            ),
            "30-60 seconds",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What kind of flowers does Audrey have a tattoo of?",
                "Those flowers",
                "a photo of a woman with a tattoo of a dog and sunflowers",
            ),
            "sunflowers",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "How long does Audrey typically walk her dogs for?",
                "",
                "Varies depending on the day, but usually for about an hour.",
            ),
            "about an hour",
        )

    def test_compact_audrey_foods(self) -> None:
        out = compact_audrey_foods(
            "What are some foods that Audrey likes eating?",
            "",
            "My favorite recipe is Chicken Pot Pie. Roasted Chicken is one of my favorites. "
            "a muffin pan filled with blueberries and muffins. Sushi is delicious!",
        )
        self.assertIn("chicken pot pie", out.lower())
        self.assertIn("sushi", out.lower())
        two = compact_audrey_foods(
            "What are some foods that Audrey likes eating?",
            "",
            "My favorite recipe is Chicken Pot Pie. Sushi is delicious!",
        )
        self.assertIn("chicken pot pie", two.lower())
        self.assertIn("sushi", two.lower())

    def test_compact_hike_plan_count(self) -> None:
        out = compact_hike_plan_count(
            "How many times did Audrey and Andew plan to hike together?",
            "",
            "I'm down for a hike with you. I can't wait for our hike with the furry friends. "
            "Yeah definitely ! I'm down for a hike with you and your furry friends.",
        )
        self.assertEqual(out, "three times")

    def test_compact_james_dev_games(self) -> None:
        out = compact_james_dev_games(
            "What kind of games has James tried to develop?",
            "Video games",
            "We created this virtual world inspired by Witcher 3. "
            "We are currently working on a new part of the football simulator.",
        )
        self.assertIn("football simulator", out.lower())
        self.assertIn("witcher", out.lower())

    def test_compact_canada_day_after_tomorrow(self) -> None:
        out = compact_canada_day_after_tomorrow(
            "When did James depart for his trip to Canada?",
            "",
            "Session time: 5:13 pm on 9 July, 2022\n"
            "James: I bought air tickets to Toronto, and I'm leaving the day after tomorrow evening.",
        )
        self.assertEqual(out, "11 July, 2022")

    def test_compact_july_countries_nuuk(self) -> None:
        out = compact_july_countries(
            "Which countries did James visit in July 2022?",
            "",
            "Air tickets to Toronto. The city of Nuuk, if you know. I stayed there quite a bit.",
        )
        self.assertIn("Canada", out)
        self.assertIn("Greenland", out)

    def test_compact_solitude_and_bottle_caps(self) -> None:
        self.assertEqual(
            compact_packed_dialogue(
                "How was John feeling on April 10, 2022?",
                "",
                "Two days ago I wanted to be alone with nature.",
            ),
            "seeking solitude",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What has John mostly found with the metal detector so far?",
                "",
                "Mostly just bottle caps, but a couple of times I found coins.",
            ),
            "bottle caps",
        )

    def test_compact_tourney_skips_goal_question(self) -> None:
        out = compact_tourney_last_night(
            "What was the main goal of the money raised from the charity tournament organized by John and his friends in May 2022?",
            "",
            "Session time: 12:37 am on 31 October, 2022.\n"
            "I held a gaming tourney with my buddies last night. "
            "Our main goal was to raise money for a dog shelter.",
        )
        self.assertEqual(out, "")
        self.assertEqual(
            compact_packed_dialogue(
                "What was the main goal of the money raised from the charity tournament organized by John and his friends in May 2022?",
                "",
                "Our main goal was to raise money for a dog shelter, which is not far from the street where I live.",
            ),
            "Raise money for a dog shelter",
        )

    def test_compact_morning_jog_skips_routine_question(self) -> None:
        out = compact_morning_jog_yesterday(
            "What activity does Deborah incorporate into her daily routine after going for a morning jog in the park?",
            "",
            "Session time: 2:00 pm on 25 February, 2023\n"
            "Yesterday I went for a morning jog. And in the evenings, I spend time with loved ones.",
        )
        self.assertEqual(out, "")
        self.assertEqual(
            compact_packed_dialogue(
                "What activity does Deborah incorporate into her daily routine after going for a morning jog in the park?",
                "",
                "And in the evenings, I spend time with loved ones.",
            ),
            "spending time with loved ones",
        )

    def test_compact_anna_community_and_snake_year_ago(self) -> None:
        out = compact_anna_community(
            "Which community activities have Deborah and Anna participated in?",
            "",
            "I bonded with Anna during yesterday's yoga class. I started a running group with Anna.",
        )
        self.assertIn("yoga", out.lower())
        self.assertIn("running", out.lower())
        self.assertEqual(
            compact_packed_dialogue(
                "When did Jolene buy her pet snake?",
                "in 2022",
                "I bought it a year ago in Paris.",
            ),
            "A year ago",
        )

    def test_compact_dave_favorite_activity(self) -> None:
        self.assertEqual(
            compact_packed_dialogue(
                "What is Dave's favorite activity?",
                "",
                "Working on cars really helps me relax. Been restoring this vintage beauty.",
            ),
            "Restoring cars",
        )

    def test_compact_dave_friends_found_car_and_frank_meet(self) -> None:
        out = compact_dave_friend_activities(
            "What activities has Dave participated in with his friends?",
            "",
            "Just been hanging out with friends at parks lately. "
            "I just got back from a road trip with my friends. "
            "I opened my car shop last week! card night sounds like a blast!",
        )
        self.assertIn("parks", out.lower())
        self.assertIn("roadtrip", out.lower().replace(" ", ""))
        self.assertEqual(
            compact_found_car_last_week(
                "When did Dave find the car he repaired and started sharing in his blog?",
                "November, 2023",
                "Session time: 5:46 pm on 2 November, 2023\n"
                "I found it last week, and it was in bad shape.",
            ),
            "last week of October 2023",
        )
        self.assertEqual(
            compact_frank_ocean_august_last_year(
                "How did Calvin meet Frank Ocean?",
                "",
                "Session time: 11:06 am on 22 August, 2023\n"
                "We started collaborating in August last year.",
            ),
            "",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "How did Calvin meet Frank Ocean?",
                "August 2022",
                "I had the opportunity to meet Frank Ocean at a music festival in Tokyo and we clicked.",
            ),
            "At a music festival in Tokyo",
        )

    def test_compact_conv49_packed_cat4(self) -> None:
        self.assertEqual(
            compact_packed_dialogue(
                "What does the bonsai tree symbolize for Evan?",
                "",
                "I got this because it symbolizes strength and resilience.",
            ),
            "strength and resilience",
        )
        bride = compact_evan_bride_after_wedding(
            "How does Evan spend his time with his bride after the wedding?",
            "",
            "We're having a family get-together tonight. "
            "We're off to Canada next month for our honeymoon. "
            "Skiing, trying local dishes.",
        )
        self.assertIn("family get-together", bride.lower())
        self.assertIn("honeymoon", bride.lower())

    def test_compact_seraphim_year_ago_skips_park(self) -> None:
        out = compact_seraphim_year_ago(
            "When did Jolene take Seraphim to the park?",
            "Sunday before 2 March, 2023",
            "Session time: 7:18 pm on 2 March, 2023\n"
            "I did take Seraphim to the park last Sunday.\n"
            "I bought it a year ago in Paris.",
        )
        self.assertEqual(out, "Sunday before 2 March, 2023")

    def test_compact_jolene_recommend_and_cats(self) -> None:
        rec = compact_jolene_recommend_games(
            "What games does Jolene recommend for Deborah?",
            "",
            "Zelda BOTW for Switch is an awesome open-world game. "
            "Animal Crossing: New Horizons is really calming. Overcooked 2.",
        )
        self.assertIn("Zelda", rec)
        self.assertIn("Animal Crossing", rec)
        cats = compact_deborah_cats(
            "Where did Deborah get her cats?",
            "",
            "Max is my mother's cat, I took him when my mother passed away. "
            "I took Luna from the shelter.",
        )
        self.assertIn("Luna", cats)
        self.assertIn("shelter", cats.lower())
        self.assertIn("Max", cats)

    def test_compact_game_developer_skips_project_question(self) -> None:
        out = compact_game_developer_weekend(
            "What project did John work on with a game developer by 7 November, 2022?",
            "",
            "Session time: 8:57 pm on 7 November, 2022.\n"
            "I had a super fun weekend - I worked with a game developer on a project.",
        )
        self.assertEqual(out, "")
        self.assertEqual(
            compact_packed_dialogue(
                "What project did John work on with a game developer by 7 November, 2022?",
                "",
                "I collaborated with a game developer to create an online board game.",
            ),
            "An online board game",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What yoga activity has Maria been trying to improve her strength and endurance?",
                "",
                "I want to get stronger and improve my endurance, and I'm trying kundalini yoga.",
            ),
            "kundalini yoga",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What did Maria plan to do later on the evening of 7 July, 2023?",
                "",
                "Well, I'm off to have dinner with some friends from the gym. Talk to you later!",
            ),
            "have dinner with friends from the gym",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "Which activity has John done apart from yoga at the studio?",
                "",
                "I've done weight training so far too. It was challenging but peaceful.",
            ),
            "weight training",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What exciting news did Maria share on 16 June, 2023?",
                "",
                "I got some great news to share - I joined a gym last week!",
            ),
            "joined a gym",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What does John believe is important for children regarding veterans?",
                "",
                "Showing them how to respect and appreciate those who served our country is important.",
            ),
            "Showing them how to respect and appreciate those who served our country",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What activities does John's family enjoy doing together?",
                "",
                "We love being outdoors - going for hikes, hanging out at the park, having picnics - plus playing board games and having movie nights at home.",
            ),
            "going for hikes, hanging out at the park, having picnics, playing board games, having movie nights",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What important values does John want to teach his kids through adopting a dog?",
                "",
                "We're considering adopting a rescue dog - for love and to teach our kids responsibility and compassion.",
            ),
            "Responsibility and compassion",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What did Jon and Gina compare their entrepreneurial journeys to?",
                "",
                "It's great we both face the same challenges, it motivates us and it's like having a partner to dance with!",
            ),
            "having a partner to dance with",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What did Gina make a limited edition line of?",
                "",
                "This hoodie isn't for sale, it's from my own collection. I made a limited edition line last week.",
            ),
            "Hoodies",
        )
        self.assertEqual(
            compact_join_gym_last_week(
                "When did Maria join a gym?",
                "",
                "Session time: 7:20 pm on 16 June, 2023.\n"
                "I got some great news to share - I joined a gym last week!",
            ),
            "The week before 16 June 2023",
        )
        self.assertEqual(
            compact_car_accident_yesterday(
                "When did Maria get in a car accident?",
                "",
                "Session time: 8:43 pm on 3 July, 2023.\n"
                "A car ran a red light and hit us, but thankfully everyone is okay.",
            ),
            "July 2, 2023",
        )
        self.assertEqual(
            compact_community_work_yesterday(
                "When did Maria take up community work with her church friends?",
                "",
                "Session time: 5:19 pm on 5 August, 2023.\n"
                "Yesterday, I took up some community work with my friends from church.",
            ),
            "August 4, 2023",
        )
        self.assertEqual(
            compact_5k_last_weekend(
                "When did John participate in a 5K charity run?",
                "",
                "Session time: 8:06 pm on 9 August, 2023.\n"
                "Last weekend, I participated in a community event. I set up a 5K charity run.",
            ),
            "first weekend of August 2023",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What states has Maria vacationed at?",
                "",
                "When I was younger, my family and I went on a road trip to Oregon. "
                "I have a picture from a vacation in Florida.",
            ),
            "Oregon, Florida",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What kind of food did Maria have on her dinner spread iwth her mother?",
                "",
                "It had lots of great things like salads, sandwiches, and homemade desserts.",
            ),
            "Salads, sandwiches, homemade desserts",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "Why did John start blogging about politics and policies?",
                "",
                "Hoping to raise awareness and start conversations to create positive change.",
            ),
            "raise awareness and start conversations to create positive change",
        )
        self.assertEqual(
            compact_camping_max_last_summer(
                "When did John go on a camping trip with Max?",
                "weekend before June 12, 2023",
                "Session time: 12:10 am on 11 August, 2023.\n"
                "Max and I had a blast on our camping trip last summer.",
            ),
            "The summer of 2022",
        )
        self.assertEqual(
            compact_adopt_shadow_last_week(
                "When did Maria adopt Shadow?",
                "",
                "Session time: 3:14 pm on 13 August, 2023.\n"
                "I just adopted this cute pup from a shelter last week. Her name is Shadow!",
            ),
            "The week before 13 August 2023",
        )
        events = compact_john_event_causes(
            "What causes has John done events for?",
            "",
            "We also organized a toy drive for kids in need. "
            "I wanted to help out by doing a community food drive. "
            "5K charity run for veterans. victims of domestic abuse.",
        )
        self.assertIn("Toy drive", events)
        self.assertIn("food drive", events.lower())
        self.assertIn("veterans", events.lower())
        passion = compact_passionate_causes(
            "What causes does John feel passionate about supporting?",
            "",
            "We need way better education and infrastructure. I care about veterans.",
        )
        self.assertIn("Veterans", passion)
        self.assertIn("infrastructure", passion.lower())
        self.assertEqual(
            compact_purple_hair_last_week(
                "When did Nate get purple hair?",
                "the week before 2 May, 2022",
                "Session time: 7:37 pm on 15 April, 2022.\n"
                "Dyed my hair last week - come see!",
            ),
            "The week before 15 April, 2022.",
        )
        self.assertEqual(
            compact_adopt_max_session(
                "When did Nate adopt Max?",
                "2019",
                "Session time: 7:49 pm on 20 May, 2022.\n"
                "I just got a new addition to the family, this is Max!",
            ),
            "May 2022",
        )
        self.assertEqual(
            compact_third_screenplay_session(
                "When did Joanna start writing her third screenplay?",
                "January, 2022",
                "Session time: 7:49 pm on 20 May, 2022.\n"
                "Is that your third one? Yep! I just got the guts to write it.",
            ),
            "May 2022",
        )
        self.assertEqual(
            compact_vegan_ice_cream_last_friday(
                "When did Nate make vegan icecream and share it with a vegan diet group?",
                "",
                "Session time: 10:55 am on 24 June, 2022.\n"
                "I made vegan ice cream last Friday and shared it with some people in my vegan diet group.",
            ),
            "The Friday before 24 June, 2022.",
        )
        self.assertEqual(
            compact_hiking_trails_count(
                "How many times has Joanna found new hiking trails?",
                "3",
                "I found an awesome hiking trail in my hometown yesterday. "
                "I went hiking and found some more amazing trails in my town.",
            ),
            "twice",
        )
        self.assertEqual(
            compact_ice_cream_this_weekend(
                "When is Joanna going to make Nate's ice cream for her family?",
                "July, 2022",
                "Session time: 10:55 am on 24 June, 2022.\n"
                "I'm going to make it for my family this weekend.",
            ),
            "The weekend of 24 June, 2022.",
        )
        self.assertEqual(
            compact_international_tourney_yesterday(
                "When did Nate win an international tournament?",
                "",
                "Session time: 8:21 pm on 22 August, 2022.\n"
                "I won an international tournament yesterday!",
            ),
            "21 August, 2022",
        )
        self.assertEqual(
            compact_almond_milk_last_friday(
                "When did Joanna make a desert with almond milk?",
                "",
                "Session time: 5:32 pm on 14 September, 2022.\n"
                "Last Friday, I made a deeeelish dessert with almond milk.",
            ),
            "The Friday before 14 September, 2022",
        )
        self.assertEqual(
            compact_tilly_session_date(
                "When did Nate get Tilly for Joanna?",
                "June, 2022",
                "Session time: 1:35 pm on 25 May, 2022.\n"
                "I got this new pup for you!",
            ),
            "25 May, 2022",
        )
        self.assertEqual(
            compact_see_you_tomorrow(
                "When did Joanna plan to go over to Nate's and share recipes?",
                "",
                "Session time: 8:13 pm on 4 November, 2022.\n"
                "I'll come over tomorrow if that's fine.",
            ),
            "5 November, 2022",
        )
        self.assertEqual(
            compact_packed_dialogue(
                "What does Joanna do to remember happy memories?",
                "",
                "I have a cork board in my room where I hang up quotes, photos, "
                "and other keepsakes. I started writing some of my favorite memories down.",
            ),
            "Hangs them on a corkboard, writes them in a notebook",
        )
        mem = compact_remember_happy_memories(
            "What does Joanna do to remember happy memories?",
            "",
            "I have a cork board in my room.\n"
            + ("x" * 500)
            + "\nI started writing some of my favorite memories down.",
        )
        self.assertIn("corkboard", mem.lower())
        self.assertIn("notebook", mem.lower())
        self.assertEqual(
            compact_scripts_rejected_count(
                "How many times has Joanna's scripts been rejected?",
                "",
                "I got a rejection letter for my script. I got another rejection from a production company.",
            ),
            "Twice",
        )
        self.assertEqual(
            compact_big_screen_count(
                "How many of Joanna's writing have made it to the big screen?",
                "",
                "One of my scripts appeared on the big screen. "
                "Another movie script was shown on the big screen last Sunday.",
            ),
            "two",
        )
        self.assertEqual(
            compact_big_screen_count(
                "How many of Joanna's writing have made it to the big screen?",
                "two",
                "shown on the big screen last Sunday. I know this is the third time it's happened.",
            ),
            "3",
        )
        self.assertEqual(
            compact_valorant_last_saturday(
                "When did Nate win a big Valorant tourney?",
                "the week before 2 May, 2022",
                "Session time: 8:10 pm on 7 November, 2022.\n"
                "I was in the final of a big Valorant tournament last Saturday, and I won!",
            ),
            "The Saturday before 7 November, 2022",
        )
        games = compact_nate_games(
            "What video games does Nate play?",
            "",
            "I usually play CS:GO. Valorant tournament last Saturday. "
            "Xeonoblade Chronicles. Street Fighter tournament. Cyberpunk 2077.",
        )
        self.assertIn("Valorant", games)
        self.assertIn("Counter-Strike", games)
        self.assertIn("Xeonoblade", games)
        pets = compact_nate_pets(
            "What pets does Nate have?",
            "",
            "I just got a new addition to the family, this is Max! "
            "a photography of three turtles sitting on rocks",
        )
        self.assertIn("dog", pets.lower())
        self.assertIn("three turtles", pets.lower())
        self.assertEqual(
            compact_nate_ice_cream_disburse(
                "How has Nate tried to disburse his vegan ice-cream recipes?",
                "",
                "Last Monday I got to teach people vegan ice cream recipes on my own cooking show!",
            ),
            "teaching others, cooking show",
        )
        rec = compact_nate_recommended(
            "What things has Nate reccomended to Joanna?",
            "",
            "I really reccomend having something like these little guys for times of stress. "
            "This trilogy is one of my faves. lord of the rings. "
            "I really like your coconut reccomendation. "
            'Xeonoblade Chronicles and it\'s been a blast!',
        )
        self.assertIn("pet", rec.lower())
        self.assertIn("Xeonoblade", rec)
        recs = compact_joanna_recs_to_nate(
            "What recommendations has Nate received from Joanna?",
            "",
            "I just watched \"Little Women\" and it was amazing! "
            "I really should start a cork board of my own shouldn't I. "
            "eternal sunshine of the spotless mind movie poster.",
        )
        self.assertIn("Little Women", recs)
        self.assertIn("cork board", recs.lower())
        recipes = compact_joanna_recipes(
            "What recipes has Joanna made?",
            "",
            "It's dairy-free vanilla with strawberry filling and coconut cream frosting. "
            "this amazing chocolate raspberry tart.",
        )
        self.assertIn("coconut cream", recipes.lower())
        self.assertIn("chocolate raspberry tart", recipes.lower())
        self.assertEqual(
            compact_nate_recipes(
                "What recipes has Nate made?",
                "",
                "I whipped up some chocolate and vanilla swirl. coconut milk ice cream.",
            ),
            "coconut milk ice cream, chocolate and vanilla swirl",
        )
        skills = compact_nate_help_skills(
            "What are the skills that Nate has helped others learn?",
            "",
            "teach people vegan ice cream recipes. reset their high scores. "
            "tips in how to improve their game.",
        )
        self.assertIn("high scores", skills.lower())
        self.assertEqual(
            compact_screenplays_count(
                "How many screenplays has Joanna written?",
                "5",
                "Is that your third one? Yep! I just got the guts to write it.",
            ),
            "three",
        )
        self.assertEqual(
            compact_nate_action_scifi(
                "What type of movies does Nate enjoy watching the most?",
                "Fantasy",
                "I love action and sci-fi movies, the effects are so cool!",
            ),
            "action and sci-fi",
        )
        self.assertEqual(
            compact_nate_fantasy_scifi(
                "What is Nate's favorite genre of movies?",
                "action and sci-fi",
                "I love fantasy and sci-fi movies, they're a great escape.",
            ),
            "Fantasy and sci-fi",
        )
        self.assertEqual(
            compact_nate_books_enjoy(
                "What kind of books does Nate enjoy?",
                "",
                "I love this series. It has adventures, magic, and great characters.",
            ),
            "Adventures and magic",
        )
        self.assertEqual(
            compact_joanna_films(
                "What kind of films does Joanna enjoy?",
                "superhero movies",
                "I really enjoy dramas and emotionally-driven films.",
            ),
            "Dramas and emotionally-driven films",
        )
        self.assertEqual(
            compact_nate_escape_movies(
                "Which activity helps Nate escape and stimulates his imagination?",
                "Playing video games.",
                "I love fantasy and sci-fi movies, they're a great escape and get my imagination going.",
            ),
            "watching fantasy and sci-fi movies",
        )
        self.assertEqual(
            compact_coconut_cream_frosting(
                "What kind of frosting did Joanna use on the cake she made recently in May 2022?",
                "White frosting.",
                "It's dairy-free vanilla with strawberry filling and coconut cream frosting.",
            ),
            "coconut cream",
        )
        self.assertEqual(
            compact_ice_cream_ingredients(
                "What are the main ingredients of the ice cream recipe shared by Nate?",
                "Coconut milk, chocolate, and vanilla.",
                "I made it with coconut milk, vanilla extract, sugar, and a pinch of salt.",
            ),
            "Coconut milk, vanilla extract, sugar, salt",
        )
        self.assertEqual(
            compact_mixed_berry_flavors(
                "Which dairy-free dessert flavors does Nate enjoy?",
                "Coconut milk",
                "I also enjoy chocolate and mixed berry flavors.",
            ),
            "chocolate and mixed berry",
        )
        self.assertEqual(
            compact_stuffed_toy_pup(
                "How does Nate describe the stuffed animal he got for Joanna?",
                "",
                "It's a stuffed animal to remind you of the good vibes.",
            ),
            "",
        )
        self.assertEqual(
            compact_stuffed_good_vibes(
                "How does Nate describe the stuffed animal he got for Joanna?",
                "stuffed toy pup",
                "Thanks! It's a stuffed animal to remind you of the good vibes.",
            ),
            "a stuffed animal to remind you of the good vibes",
        )
        self.assertEqual(
            compact_tilly_michigan(
                "Why did Joanna name the stuffed animal dog Tilly?",
                "stuffed toy pup",
                "I used to have a dog back in Michigan with that name.",
            ),
            "after a dog she had in Michigan",
        )
        self.assertEqual(
            compact_letter_touched(
                "How did Joanna feel when someone wrote her a letter after reading her blog post?",
                "14 August, 2022",
                "Their words touched me; they said my story had brought them comfort.",
            ),
            "Touched",
        )
        self.assertEqual(
            compact_unwind_bookcase(
                "What did Nate share a photo of when mentioning unwinding at home?",
                "9 October, 2022",
                "a photo of a bookcase filled with dvds and movies. Playing video games or watching movies helps me unwind.",
            ),
            "a bookcase filled with dvds and movies",
        )
        goals = compact_john_offcourt_goals(
            "What are John's goals for his career that are not related to his basketball skills?",
            "improve shooting percentage, win a championship",
            "I'm also looking into more endorsements and building my brand. "
            "I want to make a difference away from the court, like through charity or inspiring people.",
        )
        self.assertIn("endorsements", goals.lower())
        self.assertIn("brand", goals.lower())
        self.assertIn("charity", goals.lower())
        self.assertEqual(
            compact_hp_fan_reconnect_weeks(
                "After how many weeks did Tim reconnect with the fellow Harry Potter fan from California?",
                "21",
                "Session time: 4:21 pm on 16 July, 2023.\n"
                "I met a fellow Harry Potter fan I met in CA.\n"
                "Session time: 10:29 am on 9 August, 2023.\n"
                "Just skyped with that Harry Potter fan I met in CA.",
            ),
            "three weeks",
        )
        self.assertIn(
            "forum",
            compact_tim_writing(
                "What kind of writing does Tim do?",
                "Fantasy novel",
                "Last night I joined a fantasy literature forum. "
                "I've been writing about different fantasy novels, studying characters, themes, "
                "and making book recommendations. I'm in the middle of fantasy novel.",
            ).lower(),
        )
        outdoor = compact_john_outdoor_activities(
            "What outdoor activities does John enjoy?",
            "Hiking, camping, yoga, and basketball.",
            "I started surfing five years ago. Some of my hiking club friends came.",
        )
        self.assertIn("hiking", outdoor.lower())
        self.assertIn("surfing", outdoor.lower())
        self.assertEqual(
            compact_tim_most_visited_country(
                "which country has Tim visited most frequently in his travels?",
                "Ireland",
                "I went to a place in London. Harry Potter conference in the UK. trip to the UK last Friday.",
            ),
            "UK",
        )
        deals = compact_nike_gatorade_deals(
            "What kind of deals did John sign with Nike and Gatorade?",
            "Gatorade deals",
            "I just signed up Nike for a basketball shoe and gear deal. "
            "I'm also in talks with Gatorade about a potential sponsorship.",
        )
        self.assertIn("nike", deals.lower())
        self.assertIn("gatorade", deals.lower())
        self.assertEqual(
            compact_wedding_venue(
                "What type of venue did John and his girlfriend choose for their wedding ceremony?",
                "last week of September 2023",
                "We were lucky to find a lovely greenhouse venue for a smaller gathering.",
            ),
            "Greenhouse",
        )
        self.assertEqual(
            compact_wedding_last_week(
                "What type of venue did John and his girlfriend choose for their wedding ceremony?",
                "Greenhouse",
                "Session time: 3:00 pm on 2 October, 2023.\n"
                "My girlfriend and I had an amazing wedding ceremony last week.",
            ),
            "Greenhouse",
        )
        self.assertEqual(
            compact_cooking_therapy(
                "What hobby is a therapy for John when away from the court?",
                "21 October, 2023",
                "And when I'm away from the court, cooking is therapy for me.",
            ),
            "Cooking",
        )
        self.assertEqual(
            compact_italy_last_month(
                "Which month was John in Italy?",
                "June 2023",
                "Session time: 5:26 pm on 2 January, 2024.\n"
                "have you been to Italy? I had a blast there last month.",
            ),
            "December, 2023",
        )
        self.assertEqual(
            compact_smoky_mountains_photo(
                "Where did Tim capture the photography of the sunset over the mountain range?",
                "The Blue Ridge Mountains in North Carolina.",
                "I snapped that pic on my trip to the Smoky Mountains last year.",
            ),
            "Smoky Mountains",
        )
        self.assertIn(
            "feast",
            compact_thanksgiving_tradition(
                "What tradition does Tim mention they love during Thanksgiving?",
                "watching movies afterwards",
                "We love prepping the feast and talking about what we're thankful for. Plus, watching some movies afterwards.",
            ).lower(),
        )
        self.assertEqual(
            compact_teammates_four_years(
                "How long did John and his high school basketball teammates play together?",
                "Since 2019",
                "We were teammates for four years in high school.",
            ),
            "Four years",
        )
        after = compact_after_basketball_career(
            "What does John want to do after his basketball career?",
            "improve shooting percentage, win a championship",
            "I want to use my platform to make a positive difference and inspire others - maybe even start a foundation and do charity work.",
        )
        self.assertIn("foundation", after.lower())
        movies = compact_tim_fantasy_movies(
            "What fantasy movies does Tim like?",
            "Harry Potter, Game of Thrones, Lord of the Rings",
            "Harry Potter and the Philosopher's Stone. Here's a pic of my favorite, Lord of the Rings! Definitely Star Wars!",
        )
        self.assertIn("star wars", movies.lower())
        self.assertEqual(
            compact_soup_spice(
                "What spice did John add to the soup for flavor?",
                "tasty soup with sage",
                "I added some sage for a nice flavor. Enjoy!",
            ),
            "sage",
        )
        self.assertIn(
            "uk",
            compact_uk_writing_setback(
                "What was the setback Tim faced in his writing project on 21 November, 2023?",
                "last week of November 2023",
                "I tried writing a story based on my experiences in the UK, but it didn't go the way I wanted.",
            ).lower(),
        )
        self.assertEqual(
            compact_tim_learning_violin(
                "What instrument is Tim learning to play in December 2023?",
                "Piano",
                "I'm learning how to play the violin now.",
            ),
            "violin",
        )
        self.assertEqual(
            compact_piano_four_months(
                "How long has Tim been playing the piano for, as of December 2023?",
                "6 December, 2023.",
                "I've been playing for about four months now.",
            ),
            "about four months",
        )
        books = compact_john_books_read(
            "What books has John read?",
            "The Name of the Wind",
            'inspiring book, it reminds me to keep dreaming. "The Alchemist". '
            "amazing fantasy series. non-fiction books about personal development. reading \"Dune\".",
        )
        self.assertIn("alchemist", books.lower())
        self.assertIn("dune", books.lower())
        names = compact_audrey_dog_names(
            "What are the names of Audrey's dogs?",
            "Precious, Pixie",
            "Their names are Pepper, Precious and Panda. We adopted another puppy called Pixie.",
        )
        self.assertIn("pepper", names.lower())
        self.assertIn("pixie", names.lower())
        outdoor = compact_andrew_outdoor_other(
            "What outdoor activities has Andrew done other than hiking in nature?",
            "Rock climbing, bike ride, camping",
            "we took a rock climbing class. we went fishing in one of the nearby lakes. we are going camping.",
        )
        self.assertIn("fishing", outdoor.lower())
        self.assertIn("camping", outdoor.lower())
        self.assertEqual(
            compact_job_last_week(
                "When did Andrew start his new job as a financial analyst?",
                "March, 2023",
                "Session time: 1:10 pm on 27 March, 2023.\n"
                "I started a new job as a Financial Analyst last week.",
            ),
            "the week before 27 March, 2023",
        )
        self.assertEqual(
            compact_hike_audrey_next_month(
                "When is Andrew going to go hiking with Audrey?",
                "November 2023",
                "Session time: 9:48 am on 8 July, 2023.\n"
                "I'm down for a hike with you and your furry friends. Let's do it next month.",
            ),
            "August",
        )
        self.assertEqual(
            compact_beach_next_month(
                "When is Andrew planning to go to the beach with his girlfriend?",
                "August 2023",
                "Session time: 7:09 pm on 1 October, 2023.\n"
                "the gf and I are hitting the beach next month with Toby!",
            ),
            "November 2023",
        )
        self.assertEqual(
            compact_adopt_scout_other_day(
                "When did Andrew adopt Scout?",
                "2020",
                "Session time: 9:02 am on 22 November, 2023.\n"
                "I can't help myself but to adpot another dog the other day.",
            ),
            "few days before November 2023",
        )
        self.assertEqual(
            compact_first_pet_months_as_of(
                "How long has it been since Andrew adopted his first pet, as of November 2023?",
                "November, 2023",
                "Session time: 10:05 am on 11 July, 2023.\nmeet Toby, my puppy.",
            ),
            "4 months",
        )
        self.assertEqual(
            compact_positive_reinforcement_why(
                "Why did Audrey think positive reinforcement training is important for pets?",
                "June, 2023",
                "its important to have pets learn how to behave on a positive reinforcement way.",
            ),
            "To have pets learn how to behave in a positive way",
        )
        self.assertEqual(
            compact_pet_friendly_feeling(
                "How does Andrew feel about their search for a pet-friendly place?",
                "Not being able to find pet friendly spots.",
                "A bit discouraged but I'm determined to find the right place and dog.",
            ),
            "Discouraged but determined",
        )
        breeds = compact_audrey_dog_breeds(
            "What are the breeds of Audrey's dogs?",
            "Jack Russell mixes",
            "Pepper and Panda are Lab mixes, and Precious and Pixie are Chihuahua mixes.",
        )
        self.assertIn("lab", breeds.lower())
        self.assertIn("chihuahua", breeds.lower())
        self.assertEqual(
            compact_hike_two_hours(
                "How long did the trail hike that Audrey went on with her pups take?",
                "1 day",
                "The hike took us two hours and it was stunning!",
            ),
            "Two hours",
        )
        self.assertEqual(
            compact_peruvian_lilies(
                "What kind of flowers does Audrey take care of?",
                "Those flowers",
                "They're called Peruvian Lilies. They are so awesome.",
            ),
            "Peruvian Lilies",
        )
        self.assertEqual(
            compact_knee_injury_walk(
                "What was the reason Audrey couldn't walk her dogs for a period of time?",
                "The dog-training course was a big time sink.",
                "I couldn't walk my dogs because of a knee injury.",
            ),
            "Knee injury",
        )
        self.assertIn(
            "sunny",
            compact_dogs_prefer_sunny(
                "How does Audrey describe her dogs' response to snow?",
                "They were confused and hated it.",
                "They definitely prefer nice, sunny days in the grass.",
            ).lower(),
        )
        self.assertEqual(
            compact_toby_buddy_months(
                "How many months passed between Andrew adopting Toby and Buddy?",
                "4",
                "Session time: 10:05 am on 11 July, 2023.\nmeet Toby, my puppy.\n"
                "Session time: 6:12 pm on 19 October, 2023.\nI named him Buddy because he's my buddy.",
            ),
            "three months",
        )
        self.assertEqual(
            compact_buddy_scout_months(
                "How many months passed between Andrew adopting Buddy and Scout",
                "3",
                "Session time: 6:12 pm on 19 October, 2023.\nI named him Buddy because he's my buddy.\n"
                "Session time: 9:02 am on 22 November, 2023.\n"
                "we ended up going with 'Scout' for our pup.",
            ),
            "one month",
        )
        self.assertEqual(
            compact_indoor_haven_date(
                "When did Andrew make his dogs a fun indoor area?",
                "26 June, 2023",
                "Session time: 9:02 am on 22 November, 2023.\n"
                "It's like their own little safe haven.",
            ),
            "22 November, 2023",
        )
        self.assertEqual(
            compact_dog_mental_activities(
                "What type of activities does Audrey suggest for mental stimulation of the dogs?",
                "agility training, obedience training",
                "We give them lots of activities to keep them busy - puzzles, training, hide-and-seek - they love it all!",
            ),
            "puzzles, training, hide-and-seek",
        )
        self.assertEqual(
            compact_both_have_pets(
                "Do both James and John have pets?",
                "No, only James has pets. John wants one someday.",
                "By the way, my dogs. I want one so bad, but I'm not there yet. Someday!",
            ),
            "No",
        )
        self.assertEqual(
            compact_ned_adopt_last_week(
                "When did James adopt Ned?",
                "17 March, 2022",
                "Session time: 9:52 am on 12 April, 2022.\n"
                "I adopted a pup from a shelter in Stamford last week. I named it Ned.",
            ),
            "first week of April 2022",
        )
        classes = compact_james_classes(
            "What kind of classes has James joined?",
            "A course combining gaming and programming, a chess club",
            "I recently started a course that combines my passion for gaming and programming. "
            "two days ago I signed up for a cooking class.",
        )
        self.assertIn("cooking", classes.lower())
        self.assertIn("game", classes.lower())
        self.assertEqual(
            compact_sister_dogs_yesterday(
                "When did John spend time with his sister and dogs?",
                "The question contains an attribution error.",
                "Session time: 9:49 am on 22 July, 2022.\n"
                "That's my sister and my dogs. We were just chilling together yesterday.",
            ),
            "July 21, 2022",
        )
        job = compact_john_job_2022(
            "What happened to John's job situation in 2022?",
            "John left his IT job",
            "recently left my IT job after 3 years. I am loving the new job! "
            "I want to become an organizer of tournaments for various computer games.",
        )
        self.assertIn("it job", job.lower())
        self.assertIn("esports", job.lower())
        self.assertEqual(
            compact_it_job_start_year(
                "When did John start his job in IT?",
                "July 2022.",
                "Session time: 1:45 pm on 6 August, 2022.\n"
                "recently left my IT job after 3 years.",
            ),
            "2019",
        )
        tricks = compact_james_pet_tricks(
            "What kind of tricks do James's pets know?",
            "No tricks are mentioned.",
            "They can do tricks like sit, stay, paw, and rollover. He's a pro swimmer! "
            "awesome at catching frisbees in mid-air. taught my dogs how to balance on it.",
        )
        self.assertIn("frisbee", tricks.lower())
        self.assertIn("sit", tricks.lower())
        beer = compact_mcgee_beer(
            "What kind of beer does McGee's bar serve?",
            "light beers",
            "they serve a great stout there! Samantha loves a good lager beer.",
        )
        self.assertIn("stout", beer.lower())
        self.assertIn("lager", beer.lower())
        games = compact_john_new_games(
            "Which new games did John start play during the course of the conversation with James?",
            "The Witcher 3",
            "I'm currently playing AC Valhalla. I'm playing \"The Witcher 3\"! "
            "great game called FIFA 23. This game is called \"Dungeons of the Dragon\". "
            "futuristic dystopia.",
        )
        self.assertIn("valhalla", games.lower())
        self.assertIn("fifa", games.lower())
        self.assertEqual(
            compact_2d_game_summer(
                "When did John start working on his 2D Adventure mobile game?",
                "March, 2022",
                "Session time: 8:56 pm on 20 September, 2022.\n"
                "I've been working on this for the past few months. It's a 2D adventure game with puzzles.",
            ),
            "approximately summer of 2022",
        )
        events = compact_john_programming_events(
            "What kind of programming-related events has John hosted?",
            "Online programming",
            "we organized an online comp. I organized the programming seminar last week.",
        )
        self.assertIn("online", events.lower())
        self.assertIn("seminar", events.lower())
        self.assertEqual(
            compact_mother_visit_two_days_ago(
                "When did James' mother and her friend visit him?",
                "May, 2022",
                "Session time: 7:36 pm on 21 October, 2022.\n"
                "my mother came to see me with her army friend two days ago.",
            ),
            "October 19, 2022",
        )
        charity = compact_charity_tourney_games(
            "What games has John played with his friends at charity tournaments?",
            "CS:GO",
            "tournament for our favorite game, CS:GO. We played Fortnite. "
            "played Overwatch and Apex Legends.",
        )
        self.assertIn("fortnite", charity.lower())
        self.assertIn("overwatch", charity.lower())
        self.assertEqual(
            compact_family_road_trip_yesterday(
                "When did James, his family and his dogs start on a road trip together?",
                "March, 2022",
                "Session time: 5:20 pm on 5 November, 2022.\n"
                "Yesterday, we started on a road trip. It was fun spending time with the family and my dogs.",
            ),
            "November 4, 2022",
        )
        self.assertEqual(
            compact_visit_mark_josh(
                "When did James and his family visit Mark and Josh?",
                "The week before 20 April, 2022.",
                "Session time: 8:57 pm on 7 November, 2022.\n"
                "We`ve already visited my friends Josh and Mark and had such a great time!",
            ),
            "November 7, 2022",
        )
        self.assertEqual(
            compact_ego_team_advice(
                "What advice did James receive from the famous players he met at the tournament?",
                "Gaming tips.",
                "never put your ego above team success.",
            ),
            "never put your ego above team success",
        )
        self.assertEqual(
            compact_character_eyes_amazing(
                "Why did James embody the appearance of the game character from the woman he saw during a walk?",
                "Appearance of a woman he saw during a walk",
                "Her eyes and appearance amazed me so much",
            ),
            "He found her appearance and eyes amazing.",
        )
        self.assertEqual(
            compact_charity_smartphone_app(
                "What did John create for the charitable foundation that helped generate reports for analysis?",
                "A software tool (an inventory management application).",
                "now everything they need for inventory is in one application on their smartphone.",
            ),
            "computer application on smartphones",
        )
        self.assertEqual(
            compact_toronto_return_july20(
                "When did James plan to return from his trip to Toronto and Vancouver?",
                "July 11, 2022",
                "I plan to return on July 20, I’ll definitely bring you some kind of souvenir!",
            ),
            "July 20",
        )
        self.assertEqual(
            compact_board_game_dungeons(
                "What is the name of the board game John tried in September 2022?",
                "chess",
                'This game is called "Dungeons of the Dragon", very exciting!',
            ),
            "Dungeons of the Dragon",
        )
        self.assertEqual(
            compact_call_samantha(
                "What is James planning to do after receiving Samantha's phone number?",
                "Call her tomorrow to ask her out on a date.",
                "I'll definitely call her!",
            ),
            "call her",
        )
        self.assertEqual(
            compact_lager_both_enjoy(
                "What did James and Samantha discover they both enjoy at McGee's bar?",
                "27 August, 2022",
                "she loves a good lager beer. She and I have so much in common!",
            ),
            "Lager beer",
        )
        self.assertEqual(
            compact_cooking_class_price(
                "How much does James pay per cooking class?",
                "cooking class",
                "At only $10 per class, it's very cheap!",
            ),
            "$10",
        )
        self.assertEqual(
            compact_cooking_class_dough(
                "What did James learn to make in the cooking class besides omelette and meringue?",
                "cooking class",
                "they taught us how to make the dough.",
            ),
            "Dough",
        )
        self.assertEqual(
            compact_cooking_class_why(
                "Why did James sign up for a cooking class?",
                "cooking class",
                "I wanted to learn something new.",
            ),
            "He wanted to learn something new",
        )
        self.assertEqual(
            compact_cooking_class_omelette(
                "What did James prepare for the first time in the cooking class?",
                "cooking class",
                "I got a great omelette the first time!",
            ),
            "Omelette",
        )
        ideas = compact_james_idea_sources(
            "Where does James get his ideas from?",
            "notebook",
            "I get them from various sources like books, movies, and even dreams.",
        )
        self.assertIn("books", ideas.lower())
        self.assertIn("dreams", ideas.lower())
        self.assertEqual(
            compact_first_mobile_game(
                "What career milestone did John achieve recently in September 2022?",
                "2D adventure",
                "making my first mobile game! It's launching next month.",
            ),
            "making his first mobile game",
        )
        self.assertEqual(
            compact_programming_mentor_gig(
                "What kind of gig was John offered at the game dev non-profit organization?",
                "volunteer",
                "They asked me to be a programming mentor for game developers.",
            ),
            "programming mentor for game developers",
        )
        games = compact_oct31_tourney_games(
            "What games were played at the gaming tournament organized by John on 31 October, 2022?",
            "CS:GO",
            "We played Fortnite. My gaming pals and I also played Overwatch and Apex Legends.",
        )
        self.assertIn("fortnite", games.lower())
        self.assertIn("overwatch", games.lower())
        self.assertEqual(
            compact_oct31_hospital(
                "What was the purpose of the gaming tournament organized by John on 31 October, 2022?",
                "dog shelter",
                "We raised a decent amount for a children's hospital.",
            ),
            "To raise money for a children's hospital",
        )
        self.assertEqual(
            compact_move_in_together(
                "What decision did James and Samantha make on 31 October, 2022?",
                "apartment",
                "Samantha and I have decided to move in together!",
            ),
            "To move in together",
        )
        self.assertEqual(
            compact_apartment_near_mcgee(
                "Where did James and Samantha decide to live together on 31 October, 2022?",
                "McGee's bar",
                "We rented an apartment not far from McGee's bar.",
            ),
            "In an apartment not far from McGee's bar",
        )
        self.assertEqual(
            compact_apartment_why_mcgee(
                "Why did James and Samantha choose an apartment near McGee's bar?",
                "cheap",
                "You love spending time together in this bar. We just love it!",
            ),
            "They love spending time together at the bar",
        )
        self.assertEqual(
            compact_siblings_gaming_night(
                "What is John organizing with his siblings?",
                "coding",
                "Yep, I'm organizing one with my siblings next month.",
            ),
            "a gaming night",
        )
        self.assertEqual(
            compact_john_dislikes_dark_beer(
                "What type of beer does John not like?",
                "stout",
                "except I don't like dark beer.",
            ),
            "dark beer",
        )
        self.assertEqual(
            compact_medieval_castle_dream(
                "What kind of dream did James have recently?",
                "books",
                "a medieval castle with its own labyrinth full of puzzles and traps.",
            ),
            "a dream with a medieval castle full of puzzles and traps",
        )
        music = compact_john_music(
            "What kind of music does John like?",
            "guitar",
            "I'm into electronic and rock music.",
        )
        self.assertIn("electronic", music.lower())
        self.assertIn("rock", music.lower())
        self.assertEqual(
            compact_james_guitar_younger(
                "What instrument did James used to play when he was younger?",
                "drums",
                "I used to play a guitar when I was younger but haven't in a while.",
            ),
            "guitar",
        )
        self.assertEqual(
            compact_john_drums_younger(
                "What did John use to play when he was younger to let off steam?",
                "guitar",
                "Playing drums when I was younger was a fun way to let off steam.",
            ),
            "drums",
        )
        spark = compact_mario_zelda_spark(
            "What sparked James' passion for gaming when he was a kid?",
            "Nintendo",
            "I'd play Super Mario and The Legend of Zelda for hours.",
        )
        self.assertIn("mario", spark.lower())
        self.assertIn("zelda", spark.lower())
        self.assertEqual(
            compact_fifa23_hooked(
                "What game is John hooked on playing on 5 November, 2022?",
                "CS:GO",
                "I'm hooked on this great game called FIFA 23.",
            ),
            "FIFA 23",
        )
        self.assertEqual(
            compact_fifa_gamepad_timing(
                "What did John suggest James practice before playing FIFA 23 together?",
                "online",
                "all you need is a gamepad and a sense of timing.",
            ),
            "Control with a gamepad and timing",
        )
        self.assertEqual(
            compact_cousin_dog_luna(
                "What is the name of John's cousin's dog?",
                "Ned",
                "Their name is Luna.",
            ),
            "Luna",
        )
        peace = compact_grieving_peace(
            "What helped Deborah find peace when grieving deaths of her loved ones?",
            "23 January, 2023",
            "Yoga helped me find peace during a rough time. Photos give me peace during difficult times. "
            "The roses and dahlias bring me peace. Nature helps me find peace every day.",
        )
        self.assertIn("yoga", peace.lower())
        self.assertIn("dahlias", peace.lower())
        self.assertIn("nature", peace.lower())
        self.assertEqual(
            compact_rpg_video_card(
                "What kind of games is James excited to play with his new video card?",
                "slot machines",
                "I'm super into RPGs, so I'm excited about getting this video card.",
            ),
            "RPGs",
        )
        techniques = compact_time_management_techniques(
            "What time management techniques do Deborah and Jolene use?",
            "schedule",
            "I'm using the Pomodoro Technique - 25 minutes work, 5-minute break. "
            "I create a daily schedule or to-do list. The Eisenhower Matrix. started using a bullet journal.",
        )
        self.assertIn("pomodoro", techniques.lower())
        self.assertIn("eisenhower", techniques.lower())
        self.assertEqual(
            compact_yoga_meditation_years(
                "How long has Jolene been doing yoga and meditation?",
                "week before 16 August, 2023",
                "I've been doing them sporadically for about 3 years now",
            ),
            "about 3 years",
        )
        self.assertEqual(
            compact_aquarium_two_days_ago(
                "When did Jolene buy a new aquarium for Seraphim?",
                "in 2022",
                "Session time: 9:17 am on 26 June, 2023.\n"
                "new aquarium that I bought the day before yesterday.",
            ),
            "24 June, 2023",
        )
        self.assertEqual(
            compact_adopt_first_susie(
                "Which pet did Jolene adopt first - Susie or Seraphim?",
                "in 2021",
                "I bought it a year ago in Paris. I adopted her two years ago",
            ),
            "Susie",
        )
        self.assertEqual(
            compact_adopt_recent_seraphim(
                "Which pet did Jolene adopt more recently - Susie or Seraphim?",
                "in 2021",
                "I bought it a year ago in Paris. I adopted her two years ago",
            ),
            "Seraphim",
        )
        nxt = compact_next_year_projects(
            "What projects is Jolene planning for next year?",
            "aerial surveillance",
            "developing renewable energy, like solar. finding ways to supply clean water to those with limited access.",
        )
        self.assertIn("renewable", nxt.lower())
        self.assertIn("water", nxt.lower())
        rio = compact_rio_partner_activities(
            "What was Jolene doing with her partner in Rio de Janeiro?",
            "29 August, 2023",
            "We went on many excursions there. we checked out some cool yoga classes. "
            "We visited a lot of delicious cafes! visiting an old temple.",
        )
        self.assertIn("excursion", rio.lower())
        self.assertIn("temple", rio.lower())
        self.assertEqual(
            compact_been_to_rio(
                "Have Deborah and Jolene been to Rio de Janeiro?",
                "29 August, 2023",
                "trip to Rio de Janeiro. Three years ago I was also in Rio de Janeiro",
            ),
            "yes",
        )
        eng = compact_engineering_projects_list(
            "What kind of engineering projects has Jolene worked on?",
            "Balancing engineering",
            "electrical engineering project. huge robotics project. sustainable water purifier. aerial surveillance system.",
        )
        self.assertIn("electrical", eng.lower())
        self.assertIn("robotics", eng.lower())
        gifts = compact_deborah_gifts(
            "What gifts has Deborah received?",
            "A handwritten letter.",
            "Look what letter I received yesterday! The group members sent this to me! "
            "backstory of that bouquet. This quote says\"Let go of what no longer serves you.\"",
        )
        self.assertIn("letter", gifts.lower())
        self.assertIn("quote", gifts.lower())
        self.assertEqual(
            compact_confidence_boost(
                "What new outlook did Jolene gain after her mini retreat on 9 February, 2023?",
                "relaxation",
                "It was a real confidence boost.",
            ),
            "A confidence boost",
        )
        self.assertEqual(
            compact_sleep_album(
                "What album does Deborah recommend for meditation and deep relaxation?",
                "week before 12 September, 2023",
                "I'm listening to an album called 'Sleep,' which is great for meditation",
            ),
            "'Sleep'",
        )
        self.assertEqual(
            compact_snakes_partner_time(
                "How does Jolene describe the time spent with her snakes and partner?",
                "calming",
                "our time together is valuable. playing video games with my partner after a long day is a great way for me to relax.",
            ),
            "Valuable and relaxing",
        )
        self.assertEqual(
            compact_seraphim_one_year(
                "For how long has Jolene had Seraphim as a pet?",
                "in 2022",
                "I got her last year, she's a great pet. Spending time with her is so comforting.",
            ),
            "one year",
        )
        self.assertEqual(
            compact_seraphim_comforted(
                "How does Jolene feel when spending time with Seraphim?",
                "in 2022",
                "Spending time with her is so comforting.",
            ),
            "comforted",
        )
        self.assertEqual(
            compact_adopt_susie_lonely(
                "How did Jolene come to have her pet, Susie?",
                "in 2021",
                "I adopted her two years ago when I was feeling lonely and wanted some company.",
            ),
            "She adopted her two years ago when feeling lonely.",
        )
        self.assertEqual(
            compact_savasana(
                "Which yoga pose is Jolene a fan of for rest and calmness?",
                "tree pose",
                "I'm a fan of savasana - aka the corpse pose.",
            ),
            "savasana (the corpse pose)",
        )
        self.assertEqual(
            compact_yoga_three_years(
                "How long has Jolene been doing yoga?",
                "2 years",
                "Been doing it for 3 years.",
            ),
            "3 years",
        )
        self.assertEqual(
            compact_rio_yoga_classes(
                "What type of classes did Jolene and her partner check out during their trip to Rio de Janeiro on 30 August, 2023?",
                "29 August, 2023",
                "we checked out some cool yoga classes.",
            ),
            "Yoga classes",
        )
        self.assertEqual(
            compact_doctor_few_days(
                "When did Sam first go to the doctor and find out he had a weight problem?",
                "Weight problem",
                "Session time: 7:11 pm on 24 May, 2023.\n"
                "had a check-up with my doctor a few days ago and, yikes, the weight wasn't great.",
            ),
            "A few days before 24 May, 2023.",
        )
        seltzer = compact_seltzer_chocolate(
            "What new suggestion did Evan give to Sam regarding his soda and candy consumption?",
            "soda, candy",
            "swapping soda for flavored seltzer water. try dark chocolate with high cocoa content",
        )
        self.assertIn("seltzer", seltzer.lower())
        self.assertIn("chocolate", seltzer.lower())
        self.assertEqual(
            compact_dream_book(
                "What did Evan suggest Sam to check out for insights into his dream?",
                "flying over skyscrapers",
                "Maybe you should check out a dream interpretation book",
            ),
            "dream interpretation book",
        )
        self.assertEqual(
            compact_told_marriage(
                "What did Evan and his partner share with their extended family on January 5, 2024?",
                "5 January, 2024",
                "told our extended fam about our marriage yesterday",
            ),
            "their marriage",
        )
        music = compact_dave_music(
            "What kind of music does Dave listen to?",
            "Live music",
            "I've been getting into classic rock. I'm hooked on their music!",
        )
        self.assertIn("classic rock", music.lower())
        self.assertEqual(
            compact_sf_return_yesterday(
                "When did Dave return from San Francisco?",
                "San Francisco",
                "Session time: 9:19 am on 2 September, 2023.\n"
                "yesterday I came back from San Francsico with some great insights",
            ),
            "September 1, 2023",
        )
        self.assertEqual(
            compact_immerse_loves(
                "What does Dave do when he feels his creativity is frozen?",
                "3 May, 2023",
                "I usually immerse myself in something I love, like concerts",
            ),
            "immerse himself in something he loves",
        )
        self.assertEqual(
            compact_tokyo_sang_along(
                "How did the audience in Tokyo react when Calvin sang one of his songs?",
                "14 August, 2023",
                "Everyone was so into it when I played one of my songs and sang along.",
            ),
            "Everyone was so into it and sang along",
        )
        self.assertEqual(
            compact_met_frank_festival(
                "Where did Calvin and Dave meet Frank Ocean to start collaborating?",
                "At a music festival in Tokyo.",
                "we met at a festival and he said he wanted to collaborate.",
            ),
            "at a festival",
        )
        self.assertEqual(
            compact_waterfall_nearby_park(
                "Where did Dave take a stunning photo of a waterfall?",
                "White Mountains, New Hampshire",
                "I found this serene spot in a nearby park and took this pic.",
            ),
            "Nearby park",
        )


if __name__ == "__main__":
    unittest.main()
