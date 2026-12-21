"""Finite FIFO swap bays, pack inventory, chargers and aircraft turnaround."""
from collections import deque

from battery import Pack


class ServiceCenter:
    def __init__(self,config):
        self.c = config
        self.settings = config.service
        self.full = deque(Pack(config.physical_fleet+i,config.capacity_j)
                          for i in range(1,self.settings.spare_packs+1))
        self.queue = deque()
        self.spent = deque()
        self.swaps = {}
        self.charging = {}

    def enqueue(self, mission, uav):
        self.queue.append(uav.id)
        mission.record("service_queue",uav,queue_depth=len(self.queue))

    def pump(self, mission):
        s = self.settings
        if s.mode == "swap":
            while self.queue and self.full and len(self.swaps)<s.swap_bays:
                uav = mission.vehicles[self.queue.popleft()]
                pack = self.full.popleft()
                self.swaps[uav.id] = pack
                mission.record("swap_start",uav,replacement_pack=pack.id,charged_spares=len(self.full))
                mission.schedule(mission.now+s.swap_s,"swap_done",uav.id)
            while self.spent and len(self.charging)<s.chargers:
                self.start_charge(mission,self.spent.popleft())
        else:
            while self.queue and len(self.charging)<s.chargers:
                uav = mission.vehicles[self.queue.popleft()]
                self.start_charge(mission,uav.pack,uav)

    def start_charge(self, mission, pack, uav=None):
        self.charging[pack.id] = pack, uav
        mission.record("charge_start",uav,charging_pack=pack.id,starting_j=pack.joules,
                       occupied_chargers=len(self.charging))
        mission.schedule(mission.now+self.settings.charge_s,"charge_done",pack.id)

    def finish_swap(self,mission,uav):
        old = uav.pack
        uav.pack = self.swaps.pop(uav.id)
        self.spent.append(old)
        mission.record("swap_done",uav,removed_pack=old.id,charged_spares=len(self.full))
        mission.schedule(mission.now+self.settings.turnaround_s,"ready",uav.id)

    def finish_charge(self,mission,id):
        pack,uav = self.charging.pop(id)
        added = self.c.capacity_j-pack.joules
        pack.joules = self.c.capacity_j
        mission.record("charge_done",uav,charging_pack=id,added_j=added)
        if uav is None:
            self.full.append(pack)
        else:
            mission.schedule(mission.now+self.settings.turnaround_s,"ready",uav.id)

    def all_uninstalled(self):
        charging_spares = [pack for pack,uav in self.charging.values() if uav is None]
        return (*self.full,*self.spent,*self.swaps.values(),*charging_spares)
