import csv

with open("data/train.csv", "r", encoding="utf-8") as file:
    reader = csv.reader(file)

    for i, row in enumerate(reader):
        print(row)

        if i == 4:
            break