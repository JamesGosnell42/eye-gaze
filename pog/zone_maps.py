'''
zone_maps.py  --  turn a page + its red-line zoning map into numbered zones.

HOW IT WORKS (plain English):
  1. Load the clean page (doc1.png) and its zoning copy (doc1zoning.png). Same size required.
  2. Find the red lines: pixels that are strongly red AND differ from the clean page
     (so red already printed on the page is never mistaken for a zone line).
  3. Thicken the lines by a pixel so tiny gaps in hand-drawn lines still seal.
  4. Every region of the page fully enclosed by red lines becomes one zone.
     This works for rectangles, slanted lines, L-shapes, and boxes inside boxes
     (the outer zone is the outer box MINUS the inner one).
  5. Throw away: the outside area (touches the image edge) and slivers/specks.
  6. Number zones in reading order: top to bottom, then left to right.
  7. Build a LABEL IMAGE: same size as the page, each pixel holds its zone number
     (0 = on a line or outside every zone). Gaze lookup is then just labels[y, x].

RUN:  python zone_maps.py doc1.png doc1zoning.png
      -> doc1_zones.json      (zone list: number, bounding box, area, outline)
      -> doc1_zones_preview.png  (colored, numbered zones over the page: check this!)
'''
import json
import os
import sys

import cv2
import numpy as np

RED_STRENGTH = 60        #how much redder than green/blue a pixel must be to count as a line
CHANGE_FROM_PAGE = 60    #how different from the clean page it must be (ignores red printed on the page)
MIN_ZONE_AREA = 300      #regions smaller than this many pixels are specks, not zones
MIN_ZONE_SIDE = 10       #regions thinner than this (px) are slivers between double lines
ROW_TOLERANCE = 12       #zones whose tops are within this many px count as the same row


def find_zone_lines(pageImage, mapImage):
    '''Return a mask (255 = zone line) of the red lines drawn on the map.'''
    page = pageImage.astype(np.int16)
    drawn = mapImage.astype(np.int16)
    blue, green, red = cv2.split(drawn)
    strongRed = (red - np.maximum(blue, green)) > RED_STRENGTH
    changed = np.abs(drawn - page).sum(axis=2) > CHANGE_FROM_PAGE
    lineMask = (strongRed & changed).astype(np.uint8) * 255
    return cv2.dilate(lineMask, np.ones((3, 3), np.uint8), iterations=1)   #seal hairline gaps


def build_zones(pageImage, mapImage):
    '''Return (labelImage, zoneList). labelImage[y, x] = zone number, 0 = no zone.'''
    if pageImage.shape != mapImage.shape:
        raise ValueError("page and zoning map must be the same size")
    lineMask = find_zone_lines(pageImage, mapImage)
    openArea = (lineMask == 0).astype(np.uint8)                 #everything that isn't a line
    regionCount, regionLabels, stats, _ = cv2.connectedComponentsWithStats(openArea, connectivity=4)

    pageH, pageW = openArea.shape
    keptRegions = []
    for regionNumber in range(1, regionCount):
        x, y, w, h, area = stats[regionNumber]
        touchesEdge = x == 0 or y == 0 or x + w == pageW or y + h == pageH
        if touchesEdge or area < MIN_ZONE_AREA or min(w, h) < MIN_ZONE_SIDE:
            continue
        keptRegions.append((regionNumber, int(x), int(y), int(w), int(h), int(area)))

    #reading order: group into rows by top edge, then left to right inside each row
    keptRegions.sort(key=lambda region: (region[2], region[1]))
    rows = []
    for region in keptRegions:
        if rows and abs(region[2] - rows[-1][0][2]) <= ROW_TOLERANCE:
            rows[-1].append(region)
        else:
            rows.append([region])
    ordered = [region for row in rows for region in sorted(row, key=lambda r: r[1])]

    labelImage = np.zeros((pageH, pageW), np.int32)
    zoneList = []
    for zoneNumber, (regionNumber, x, y, w, h, area) in enumerate(ordered, start=1):
        regionMask = (regionLabels == regionNumber).astype(np.uint8)
        labelImage[regionMask == 1] = zoneNumber
        contours, _ = cv2.findContours(regionMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = max(contours, key=cv2.contourArea).reshape(-1, 2).tolist()
        zoneList.append({"zone": zoneNumber, "bbox": [x, y, w, h], "area": area, "outline": outline})
    return labelImage, zoneList


def zone_at(labelImage, x, y):
    '''Zone number at page pixel (x, y); 0 = on a line, outside zones, or off the page.'''
    pageH, pageW = labelImage.shape
    if 0 <= int(x) < pageW and 0 <= int(y) < pageH:
        return int(labelImage[int(y), int(x)])
    return 0


def draw_preview(pageImage, labelImage, zoneList):
    '''Colored, numbered zones over the page, for checking the result by eye.'''
    colorTable = np.random.default_rng(7).integers(60, 255, size=(len(zoneList) + 1, 3)).astype(np.uint8)
    colorTable[0] = 0
    tint = colorTable[labelImage]
    preview = pageImage.copy()
    inZone = labelImage > 0
    preview[inZone] = (0.55 * pageImage[inZone] + 0.45 * tint[inZone]).astype(np.uint8)
    for zone in zoneList:
        x, y, w, h = zone["bbox"]
        cv2.putText(preview, str(zone["zone"]), (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 2)
        cv2.putText(preview, str(zone["zone"]), (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1)
    return preview


def load_zone_map(pagePath, mapPath):
    '''Everything the tracker needs: (pageImage, labelImage, zoneList).'''
    pageImage = cv2.imread(pagePath)
    mapImage = cv2.imread(mapPath)
    if pageImage is None or mapImage is None:
        raise FileNotFoundError(f"could not read {pagePath} or {mapPath}")
    labelImage, zoneList = build_zones(pageImage, mapImage)
    return pageImage, labelImage, zoneList


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python zone_maps.py page.png pagezoning.png")
    pagePath, mapPath = sys.argv[1], sys.argv[2]
    pageImage, labelImage, zoneList = load_zone_map(pagePath, mapPath)

    baseName = os.path.splitext(pagePath)[0]
    with open(f"{baseName}_zones.json", "w") as jsonFile:
        json.dump({"page": os.path.basename(pagePath), "size": list(pageImage.shape[:2]),
                   "zones": zoneList}, jsonFile)
    cv2.imwrite(f"{baseName}_zones_preview.png", draw_preview(pageImage, labelImage, zoneList))
    print(f"{len(zoneList)} zones found -> {baseName}_zones.json, {baseName}_zones_preview.png")
