"""Phase 0 camera geometry with independently resumable serpentine cell blocks."""
from itertools import groupby

from routes import hold, motion, transit


class Coverage:
    def __init__(self, world, config):
        self.config = config
        self.cells = {cell.id: cell for cell in world.cells}
        self.tasks = world.tasks
        self.by_grid = {grid.id: [] for grid in world.grids}
        for cell in sorted(world.cells, key=lambda c: (c.grid, c.column, c.row if c.column % 2 == 0 else -c.row)):
            self.by_grid[cell.grid].append(cell.id)
        self.groups = {key: (key, *(t.id for t in world.followups.get(key, ()))) for key in self.cells}
        ordered = [task for keys in self.groups.values() for task in keys]
        if len(ordered) != len(self.tasks) or set(ordered) != self.tasks.keys():
            raise ValueError('Route inventory differs from world tasks')

    def blocks(self, grid, select):
        return tuple(keys for cell in self.by_grid[grid]
                     if (keys := tuple(key for key in self.groups[cell] if select(key))))

    def contiguous(self, blocks):
        indexes = {cell: index for grid in self.by_grid.values() for index, cell in enumerate(grid)}
        for _, series in groupby(enumerate(blocks), key=lambda item: indexes[self.tasks[item[1][0]].cell] - item[0]):
            yield tuple(block for _, block in series)

    def operations(self, keys, point, previous, entry, more):
        config = self.config
        cell = self.cells[self.tasks[keys[0]].cell]
        center = cell.center
        ops = []
        if entry:
            ops.append(transit(point, center, config, entry))
            if entry == 'outbound':
                if config.airborne_wait_s:
                    ops.append(hold('entry_wait', center, config.airborne_wait_s, 'waiting'))
                if config.status_report_s:
                    ops.append(hold('status', center, config.status_report_s, 'communication'))
        elif point != center:
            old = self.cells[previous] if previous else None
            if old and old.column != cell.column:
                ops.extend((hold('turn', point, config.turn_90_s, 'turn'),
                            motion('transition', point, center, config.survey_speed_mps, 'survey'),
                            hold('turn', center, config.turn_90_s, 'turn')))
            else:
                ops.append(motion('scan', point, center, config.survey_speed_mps, 'survey'))
        for index, key in enumerate(keys):
            task = self.tasks[key]
            if task.kind == 'coverage':
                ops.append(hold('capture', center, 0., 'survey', key))
                continue
            if task.point != center:
                ops.extend((hold('turn', center, config.turn_90_s, 'turn'),
                            motion('observation_transit', center, task.point, config.survey_speed_mps, 'survey')))
            ops.append(hold('observation', task.point, config.observation_dwell_s, 'hover', key))
            if task.point != center and (more or index + 1 < len(keys)):
                ops.extend((hold('turn', task.point, 2 * config.turn_90_s, 'turn'),
                            motion('observation_transit', task.point, center, config.survey_speed_mps, 'survey'),
                            hold('turn', center, config.turn_90_s, 'turn')))
        return tuple(ops)
