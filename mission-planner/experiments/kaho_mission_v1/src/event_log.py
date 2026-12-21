"""Ordered, self-describing mission events."""
import gzip
import io
import json


class EventLog:
    def __init__(self):
        self.rows = []

    def add(self,time,event,uav=None,grid=None,**details):
        row = dict(seq=len(self.rows),time_s=time,event=event,uav=None if uav is None else uav.id,
                   grid=grid if grid is not None else (uav.grid if uav else None),
                   sortie=uav.sortie if uav else None, state=uav.state.value if uav else None,
                   x_m=uav.point[0] if uav else None,y_m=uav.point[1] if uav else None,
                   pack=uav.pack.id if uav else None,battery_j=uav.pack.joules if uav else None)
        row.update(details)
        assert not self.rows or time >= self.rows[-1]["time_s"]-1e-8
        self.rows.append(row)

    def write(self,path):
        with path.open("wb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=5) as z:
            with io.TextIOWrapper(z,encoding="utf-8",newline="\n") as out:
                out.writelines(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n" for row in self.rows)
