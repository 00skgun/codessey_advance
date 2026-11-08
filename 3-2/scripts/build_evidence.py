"""Export inspectable event strips, full frame timelines, and real-video samples."""
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tracker import Tracker
from vision import MotionDetector


def main():
    out=ROOT/"outputs"
    with (out/"frame_associations.csv").open(encoding="utf-8-sig") as f:
        trace=list(csv.DictReader(f))
    events=json.loads((ROOT/"data/synthetic/events.json").read_text())
    # Every source frame gets one cell. Values are printed whenever the ID changes.
    sheet=Image.new("RGB",(1150,1100),"white")
    draw=ImageDraw.Draw(sheet)
    draw.text((10,10),"Every cell = one frame | gray = missing | black = >=50% occluded (excluded)",fill="black")
    y=38
    for event in events:
        rows=[r for r in trace if r["video"]==event["video"] and int(r["trial"])==event["trial"]]
        for obj in sorted({int(r["object_id"]) for r in rows}):
            values=sorted([r for r in rows if int(r["object_id"])==obj],key=lambda r:int(r["frame"]))
            draw.text((10,y+2),f"{event['condition']} #{event['trial']} G{obj}",fill="black")
            last=None
            for r in values:
                identity=int(r["track_id"]) if r["track_id"] else None
                x=200+(int(r["frame"])-event["start"])*9
                if r["excluded"]=="True":
                    color=(0,0,0)
                elif identity is None:
                    color=(200,200,200)
                else:
                    color=tuple(int(v) for v in np.random.default_rng(identity).integers(80,220,3))
                draw.rectangle((x,y,x+8,y+15),fill=color)
                if identity != last and identity is not None:
                    draw.text((x,y+1),str(identity),fill="black")
                last=identity
            y+=25
    sheet.crop((0,0,1150,y+5)).save(out/"event_timelines.png")

    events=[e for e in events if e["condition"]=="overlap"]
    sheet=Image.new("RGB",(1440,1400),"white")
    capture=cv2.VideoCapture(str(ROOT/"data/synthetic/overlap.avi"))
    detector=MotionDetector()
    tracker=Tracker()
    lookup={}
    for event in events:
        for col,local in enumerate([8,31,32,33,34,35]):
            lookup[event["start"]+local]=(event["trial"]-1,col)
    frame=0
    while True:
        ok,image=capture.read()
        if not ok:
            break
        boxes,_=detector.detect(image)
        tracks=tracker.update(boxes if frame>=5 else [])
        if frame in lookup:
            for t in tracks:
                x,y,w,h=t.box
                cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),1)
                cv2.putText(image,f"T{t.id}",(x,y-5),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),1)
            crop=cv2.resize(image[90:220],(240,110))
            row,col=lookup[frame]
            sheet.paste(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)),(col*240,row*140+25))
            d=ImageDraw.Draw(sheet)
            d.text((col*240+5,row*140+4),f"trial {row+1} frame {frame}",fill="black")
        frame+=1
    capture.release()
    sheet.save(out/"overlap_review.jpg")

    for video,name,frames in [("real_demo.avi","real_review.jpg",[10,20,25,30,35,40,60,70,80,100,150,160]),("target_demo.avi","target_review.jpg",[10,50,90])]:
        capture=cv2.VideoCapture(str(out/video))
        sheet=Image.new("RGB",(1440,380*((len(frames)+2)//3)),"white")
        draw=ImageDraw.Draw(sheet)
        for i,index in enumerate(frames):
            capture.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,image=capture.read()
            if not ok:
                raise OSError(f"Could not read {video} frame {index}")
            x,y=i%3*480,i//3*380
            sheet.paste(Image.fromarray(cv2.cvtColor(cv2.resize(image,(480,360)),cv2.COLOR_BGR2RGB)),(x,y+20))
            draw.text((x+5,y+3),f"{name} frame {index}",fill="black")
        capture.release()
        sheet.save(out/name)
    print("Wrote frame timelines and visual review sheets")


if __name__=="__main__":
    main()
