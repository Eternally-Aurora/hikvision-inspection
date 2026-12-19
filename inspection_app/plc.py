from dataclasses import dataclass


@dataclass
class SimulatedPLC:
    # 两种模式共用这组状态；connected 表示图像源已连接，不代表 TCP 已连接。
    connected: bool = False
    trigger: bool = False
    busy: bool = False
    done: bool = False
    ack: bool = False
    fault: bool = False
    result: bool | None = None
    sequence: int = 0
    active_job: int | None = None

    @property
    def ready(self):
        return (self.connected and not self.trigger and not self.busy
                and not self.done and not self.ack and not self.fault)

    def set_trigger(self, high):
        # 只有从低到高且处于就绪状态才接受任务，持续高电平不会连续拍照。
        was_ready = self.ready
        rising = bool(high) and not self.trigger
        self.trigger = bool(high)
        if not rising or not was_ready:
            return None
        self.sequence += 1
        self.active_job = self.sequence
        self.result = None
        self.busy = True
        return self.active_job

    def complete(self, job, go):
        if job != self.active_job or not self.busy:
            return False
        # 先写结果，再置完成位；GO 和 NG 都需要 Done 通知，并保持到确认。
        self.result = bool(go)
        self.busy = False
        self.done = True
        return True

    def fail(self, job):
        if job != self.active_job or not self.busy:
            return False
        self.active_job = None
        self.busy = False
        self.done = False
        self.result = None
        self.fault = True
        return True

    def acknowledge(self):
        # ACK 只清除完成状态；本次结果保留至下一次触发或手动复位。
        if not self.done:
            return False
        self.ack = True
        self.done = False
        self.active_job = None
        return True

    def release_ack(self):
        self.ack = False

    def reset(self):
        if self.busy:
            raise RuntimeError("检测进行中，不能复位")
        self.active_job = None
        self.trigger = self.done = self.ack = self.fault = False
        self.result = None
