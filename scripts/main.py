"""Run the terminal questionnaire and display a validated learner profile."""

if __package__:
    from .adpy_genai_course_recommendation.questionnaire import main
else:
    from adpy_genai_course_recommendation.questionnaire import main


if __name__ == '__main__':
    main()
