
def identify_student(embedding, students, recognizer):

    scores = []

    for student in students:

        if not student["embeddings"]:
            continue

        best_score = max(
            recognizer.compare(embedding, saved)
            for saved in student["embeddings"]
        )

        scores.append((best_score, student))

    if not scores:
        return None, None

    scores.sort(
        key=lambda item: item[0],
        reverse=True
    )

    best_score, best_student = scores[0]

    if best_score < recognizer.threshold:
        return None, best_score

    if len(scores) > 1:

        second_score = scores[1][0]

        if best_score - second_score < 0.05:
            return None, best_score

    return best_student, best_score
