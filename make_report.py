"""Generate the one-page PDF from the same results the website uses."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from models import train_models


OUTPUT = Path(__file__).parent / "output" / "pdf" / "iris-model-comparison.pdf"
GREEN = colors.HexColor("#203e32")
INK = colors.HexColor("#212c25")
PALE = colors.HexColor("#e6efe3")
TITLE = ParagraphStyle("Title", fontName="Times-Bold", fontSize=36, leading=40, textColor=GREEN)
HEADING = ParagraphStyle("Heading", fontName="Helvetica-Bold", fontSize=13, leading=17,
                         spaceBefore=15, spaceAfter=5, textColor=GREEN)
BODY = ParagraphStyle("Body", fontSize=10.5, leading=15, spaceAfter=7,
                      textColor=INK, alignment=TA_LEFT)


def main():
    _, best, _, results, _ = train_models()
    winner = next(result for result in results if result["name"] == best)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [["Model", "5-fold validation", "Held-out accuracy"]]
    rows.extend([
        result["name"], f"{result['validation']:.2%}", f"{result['holdout']:.2%}"
    ] for result in results)
    winner_row = next(index for index, row in enumerate(rows) if row[0] == best)
    table = Table(rows, colWidths=[174, 130, 130], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), GREEN),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, winner_row), (-1, winner_row), PALE),
        ("FONTNAME", (0, winner_row), (-1, winner_row), "Helvetica-Bold"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, PALE),
    ]))
    story = [
        Paragraph("Iris Model Lab", TITLE),
        Spacer(1, 8),
        Paragraph("Comparing a decision tree, bagging, and gradient boosting", BODY),
        Paragraph("The task", HEADING),
        Paragraph("Predict one of three iris species from sepal length, sepal width, petal length, "
                  "and petal width. The Iris dataset has 150 flowers, with 50 of each species.", BODY),
        Paragraph("How the models learn", HEADING),
        *[Paragraph(f"<b>{result['name']}.</b> {result['description']}", BODY)
          for result in results],
        Paragraph("How we compared them", HEADING),
        Paragraph("We split the data into 120 training and 30 held-out rows, preserving the species "
                  "balance. Each model used the same five validation folds within the training set. "
                  "Accuracy is the share of predictions that match the recorded species.", BODY),
        table,
        Paragraph(f"Selected model: {best}", HEADING),
        Paragraph(f"{best} had the highest mean validation accuracy ({winner['validation']:.2%}). "
                  "The simpler model wins any tie. We fitted the selected model on all 120 training "
                  f"rows. It correctly classified {round(winner['holdout'] * 30)} of the 30 held-out "
                  "flowers. The small dataset supports a classroom demonstration. Performance on "
                  "other collections or species remains unknown.", BODY),
        Paragraph("Try it on the website", HEADING),
        Paragraph("Open Run model, pick Training or Held-out, and enter a row number. The backend "
                  "returns the predicted species, recorded species, and four input measurements.", BODY),
        Paragraph('Dataset source: <link href="https://scikit-learn.org/stable/modules/generated/'
                  'sklearn.datasets.load_iris.html" color="#245840">scikit-learn Iris dataset</link>.', BODY),
    ]
    SimpleDocTemplate(str(OUTPUT), title="Iris Model Lab - Model comparison",
                      topMargin=52, bottomMargin=45, leftMargin=65, rightMargin=65).build(story)
    print(OUTPUT)


if __name__ == "__main__":
    main()
