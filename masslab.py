"""CPU mass-coupling solver, strict byte records, and a scalar metric learner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
_LIB_NAME = "libmass.dylib" if sys.platform == "darwin" else "libmass.so"


def solve(cost, a, b, epsilon=0.5, limit=2000, tolerance=1e-10):
    n, m = len(a), len(b)
    if not n or not m or len(cost) != n or any(len(row) != m for row in cost):
        raise ValueError("incompatible matrix")
    if type(limit) is not int or limit < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid iteration settings")
    values = [float(v) for row in cost for v in row]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite cost")
    array = lambda items: (ct.c_double * len(items))(*items)
    native = ct.CDLL(os.environ.get("MASSLAB_LIB", str(ROOT / "build" / _LIB_NAME))).balance
    ptr = ct.POINTER(ct.c_double)
    native.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr, ct.c_double, ct.c_int,
                       ct.c_double, ptr, ptr, ptr, ptr]
    native.restype = ct.c_int
    p, f, g, residual = array([0.] * (n*m)), array([0.]*n), array([0.]*m), ct.c_double()
    count = native(n, m, array(values), array(a), array(b), epsilon, limit, tolerance,
                   p, f, g, ct.byref(residual))
    if count < 0:
        raise ValueError("invalid or unrepresentable transport problem")
    plan = [list(p[i*m:(i+1)*m]) for i in range(n)]
    value = math.fsum(p[k]*values[k] + epsilon*p[k]*(math.log(p[k])-1)
                      for k in range(n*m) if p[k] > 0)
    return dict(plan=plan, value=value, source_potential=list(f), target_potential=list(g),
                converged=count > 0, iterations=count or limit, residual=residual.value)


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate key " + key)
        obj[key] = value
    return obj


def validate(obj):
    if not isinstance(obj, dict) or set(obj) != {"id", "x", "y", "a", "b", "epsilon"}:
        raise ValueError("record fields must be id,x,y,a,b,epsilon")
    if not isinstance(obj["id"], str) or not obj["id"]:
        raise ValueError("id must be a nonempty string")
    x, y = obj["x"], obj["y"]
    if not isinstance(x, list) or not isinstance(y, list) or not x or not y:
        raise ValueError("empty embedding set")
    width = len(x[0]) if isinstance(x[0], list) else 0
    if width < 1 or any(not isinstance(row,list) or len(row)!=width for row in x+y):
        raise ValueError("embedding shape")
    numbers = [v for row in x+y for v in row]
    for key, count in (("a",len(x)), ("b",len(y))):
        if not isinstance(obj[key], list) or len(obj[key]) != count:
            raise ValueError("mass shape")
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in obj[key]):
            raise ValueError("mass must be positive finite")
    numbers += obj["a"] + obj["b"] + [obj["epsilon"]]
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in numbers):
        raise ValueError("values must be finite numbers")
    if obj["epsilon"]<=0 or not math.isclose(math.fsum(obj["a"]),math.fsum(obj["b"]),rel_tol=1e-12,abs_tol=0):
        raise ValueError("unequal total mass or epsilon")
    return obj


def validate_explicit(obj):
    if not isinstance(obj,dict) or not {"id","cost","a","b","epsilon"} <= set(obj) or \
       set(obj) - {"id","cost","a","b","epsilon","symmetric"}:
        raise ValueError("explicit record fields must be id,cost,a,b,epsilon[,symmetric]")
    if not isinstance(obj["id"],str) or not obj["id"]:
        raise ValueError("id must be a nonempty string")
    cost=obj["cost"]
    if not isinstance(cost,list) or not cost or any(
            not isinstance(row,list) or not row for row in cost):
        raise ValueError("empty cost matrix")
    n,m=len(cost),len(cost[0])
    if any(len(row)!=m for row in cost):
        raise ValueError("cost matrix shape")
    if any(type(v) not in (int,float) or not math.isfinite(v)
           for row in cost for v in row):
        raise ValueError("cost must be finite numbers")
    for key,count in (("a",n),("b",m)):
        if not isinstance(obj[key],list) or len(obj[key])!=count:
            raise ValueError("mass shape")
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0
               for v in obj[key]):
            raise ValueError("mass must be positive finite")
    if type(obj["epsilon"]) not in (int,float) or not math.isfinite(obj["epsilon"]) \
       or obj["epsilon"]<=0:
        raise ValueError("epsilon must be positive finite")
    if not math.isclose(math.fsum(obj["a"]),math.fsum(obj["b"]),rel_tol=1e-12,abs_tol=0):
        raise ValueError("unequal total mass")
    if obj.get("symmetric",False) and n != m:
        raise ValueError("symmetric costs require a square matrix")
    return obj


class Reader:
    def __init__(self, limit=4*1024*1024):
        self.buffer=bytearray()
        self.offset=0
        self.limit=limit
        self.failed=False

    def feed(self, data, final=False):
        if self.failed:
            raise ValueError("reader already failed")
        self.buffer.extend(data)
        result=[]
        try:
            while b"\n" in self.buffer:
                end=self.buffer.index(10)
                if end>self.limit:
                    raise ValueError("record too large")
                raw=bytes(self.buffer[:end])
                del self.buffer[:end+1]
                here=self.offset
                self.offset+=end+1
                if raw.strip():
                    try:
                        result.append(validate(json.loads(raw.decode("utf-8"),object_pairs_hook=_object)))
                    except (ValueError,UnicodeError) as error:
                        raise ValueError("byte %d: %s"%(here,error)) from error
            if len(self.buffer)>self.limit:
                raise ValueError("record too large")
            if final and self.buffer:
                raise ValueError("truncated record at byte %d"%self.offset)
        except Exception:
            self.failed=True
            raise
        return result


def records(path, chunk=4096):
    parser=Reader()
    with open(path,"rb") as source:
        while True:
            data=source.read(chunk)
            if not data:
                yield from parser.feed(b"",final=True)
                return
            yield from parser.feed(data)


# Coordinate text: a whitespace token stream describing explicit sparse costs.
#
#   problem <id> n <int> m <int> epsilon <decimal> [symmetric] entries <int>
#   a <positive decimal> ...
#   b <positive decimal> ...
#   <row int> <col int> <decimal contribution> ...
#   end
#
# "#" begins a comment that runs to the next newline and is ignored. Tokens are
# split on arbitrary whitespace, so a decimal exponent split across feed chunks
# is reassembled; multiple contributions at one coordinate are summed. In
# symmetric mode the matrix must be square: an off-diagonal entry contributes to
# both (i,j) and (j,i), a diagonal entry counts once, and entries declared in
# both halves are summed. Coordinates never named stay exactly zero, which is a
# normal edge rather than a forbidden one. Any malformed problem is rejected as a
# whole while previously completed problems remain available.
_NUMBER=re.compile(rb"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_INTEGER=re.compile(rb"^\d+$")
_KEYWORDS={b"problem",b"n",b"m",b"epsilon",b"symmetric",b"entries",b"a",b"b",b"end"}


def _is_space(byte):
    return byte in b" \t\n\r\v\f"


def _decimal(token):
    if not _NUMBER.match(token):
        raise ValueError("number syntax")
    value=float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite number")
    return value


def _index(token, size):
    if not _INTEGER.match(token):
        raise ValueError("coordinate syntax")
    value=int(token)
    if value < 0 or value >= size:
        raise ValueError("coordinate outside declared matrix")
    return value


class CoordinateReader:
    """Streaming parser; UTF-8 bytes may be fed in arbitrary chunks."""

    def __init__(self, limit=4*1024*1024):
        self.buffer=bytearray()
        self.offset=0
        self.limit=limit
        self.failed=False
        self.errors=[]
        self._comment=False
        self._sync=True
        self._problem=None
        self._stage=None
        self._triple=[]
        self._entry_pos=0
        self._ready=[]

    def _reject(self, message):
        self.errors.append(dict(byte=self.offset, error=message))
        self._comment=False
        self._sync=True
        self._problem=None
        self._stage=None
        self._triple=[]
        self._entry_pos=0

    def _new_problem(self, token):
        try:
            ident=token.decode("utf-8")
        except UnicodeError as error:
            raise ValueError("problem id is not utf-8") from error
        if not ident:
            raise ValueError("problem id must be nonempty")
        self._problem=dict(id=ident, n=None, m=None, epsilon=None,
                           symmetric=False, declared=None, seen=0,
                           a=[], b=[], sparse={})
        self._stage="header"
        self._entry_pos=0

    def _header(self, token):
        problem=self._problem
        if token==b"n":
            self._stage="h_n"
        elif token==b"m":
            self._stage="h_m"
        elif token==b"epsilon":
            self._stage="h_epsilon"
        elif token==b"entries":
            self._stage="h_entries"
        elif token==b"symmetric":
            if problem["symmetric"]:
                raise ValueError("duplicate symmetric flag")
            problem["symmetric"]=True
        elif token==b"a":
            if problem["n"] is None or problem["m"] is None or \
               problem["epsilon"] is None or problem["declared"] is None:
                raise ValueError("incomplete problem header")
            self._stage="a"
        else:
            raise ValueError("unexpected token in problem header")

    def _header_value(self, token):
        problem=self._problem
        stage=self._stage
        if stage=="h_n":
            if not _INTEGER.match(token):
                raise ValueError("n must be a nonnegative integer")
            if problem["n"] is not None:
                raise ValueError("duplicate n declaration")
            problem["n"]=int(token)
        elif stage=="h_m":
            if not _INTEGER.match(token):
                raise ValueError("m must be a nonnegative integer")
            if problem["m"] is not None:
                raise ValueError("duplicate m declaration")
            problem["m"]=int(token)
        elif stage=="h_epsilon":
            if problem["epsilon"] is not None:
                raise ValueError("duplicate epsilon declaration")
            problem["epsilon"]=_decimal(token)
        elif stage=="h_entries":
            if not _INTEGER.match(token):
                raise ValueError("entries must be a nonnegative integer")
            if problem["declared"] is not None:
                raise ValueError("duplicate entries declaration")
            problem["declared"]=int(token)
        self._stage="header"

    def _entry(self, token):
        problem=self._problem
        if self._entry_pos == 0:
            self._triple.append(_index(token,problem["n"]))
            self._entry_pos=1
        elif self._entry_pos == 1:
            self._triple.append(_index(token,problem["m"]))
            self._entry_pos=2
        else:
            self._triple.append(_decimal(token))
            i,j,value=self._triple
            self._triple=[]
            self._entry_pos=0
            problem["seen"] += 1
            sparse=problem["sparse"]
            # Both positions accumulate; multiple statements at one coordinate
            # are summed. Off-diagonal symmetric statements therefore feed both
            # the named cell and its transpose, and statements in both halves
            # add together at each shared location.
            sparse[(i,j)]=sparse.get((i,j),0.0)+value
            if problem["symmetric"] and i != j:
                sparse[(j,i)]=sparse.get((j,i),0.0)+value

    def _finish(self):
        problem=self._problem
        n,m=problem["n"],problem["m"]
        declared=problem["declared"]
        if problem["symmetric"] and n != m:
            raise ValueError("symmetric costs require a square matrix")
        if n < 1 or m < 1:
            raise ValueError("matrix dimensions must be positive")
        if problem["epsilon"] is None or problem["epsilon"] <= 0:
            raise ValueError("epsilon must be positive finite")
        if len(problem["a"]) != n:
            raise ValueError("source margin count does not match n")
        if len(problem["b"]) != m:
            raise ValueError("target margin count does not match m")
        if any(not math.isfinite(v) or v <= 0 for v in problem["a"]+problem["b"]):
            raise ValueError("margins must be positive finite")
        total_a,total_b=math.fsum(problem["a"]),math.fsum(problem["b"])
        if not (math.isfinite(total_a) and math.isfinite(total_b)) or \
           not math.isclose(total_a,total_b,rel_tol=1e-12,abs_tol=0):
            raise ValueError("unequal or nonfinite total mass")
        cost=[[0.0]*m for _ in range(n)]
        for (i,j),value in problem["sparse"].items():
            if not math.isfinite(value):
                raise ValueError("nonfinite cost sum")
            cost[i][j]=value
        if problem["seen"] != declared:
            raise ValueError("declared entry count does not match statements")
        record=dict(id=problem["id"], cost=cost, a=problem["a"], b=problem["b"],
                    epsilon=problem["epsilon"], symmetric=problem["symmetric"])
        self._ready.append(validate_explicit(record))

    def _handle(self, token):
        if self._sync:
            if token != b"problem":
                raise ValueError("text outside a problem block")
            self._sync=False
            self._stage="id"
            return
        if self._stage=="id":
            if token in _KEYWORDS:
                raise ValueError("problem id missing")
            self._new_problem(token)
            return
        if self._stage=="header":
            if token==b"end":
                self._finish()
                self._sync=True
                self._problem=None
                return
            self._header(token)
            return
        if self._stage in ("h_n","h_m","h_epsilon","h_entries"):
            self._header_value(token)
            return
        if self._stage=="a":
            if token==b"b":
                self._stage="margin_b"
                self._entry_pos=0
            else:
                self._problem["a"].append(_decimal(token))
            return
        if self._stage=="margin_b":
            if token==b"end":
                self._finish()
                self._sync=True
                self._problem=None
                return
            self._problem["b"].append(_decimal(token))
            if len(self._problem["b"]) == self._problem["m"]:
                self._stage="b"
            return
        if self._stage=="b":
            if token==b"end":
                if self._triple:
                    raise ValueError("truncated coordinate entry")
                self._finish()
                self._sync=True
                self._problem=None
            else:
                self._entry(token)
            return
        raise ValueError("parser state error")

    def feed(self, data, final=False):
        if self.failed:
            raise ValueError("reader already failed")
        self.buffer.extend(data)
        emitted=[]
        try:
            pos=0
            size=len(self.buffer)
            while pos < size:
                if self._comment:
                    if self.buffer[pos] == 10:
                        self._comment=False
                    pos += 1
                    continue
                if _is_space(self.buffer[pos]):
                    pos += 1
                    continue
                if self.buffer[pos] == 35:
                    self._comment=True
                    pos += 1
                    continue
                # Scan one whitespace-delimited token.
                start=pos
                pos += 1
                while pos < size and not _is_space(self.buffer[pos]) and \
                        self.buffer[pos] != 35:
                    pos += 1
                if pos < size and self.buffer[pos] == 35:
                    self._comment=True
                # A delimiter inside the buffer terminates the token. On the
                # final feed a trailing token is terminated by end of stream;
                # otherwise the tail is held back so a decimal exponent can span
                # chunk boundaries.
                delimited = pos < size
                if not delimited and not final:
                    pos=start
                    break
                token=bytes(self.buffer[start:pos])
                if len(token) > self.limit:
                    raise ValueError("token too large")
                absolute=self.offset+start
                try:
                    self._handle(token)
                except (ValueError,UnicodeError) as error:
                    if not delimited:
                        # An unterminated trailing token is a framing failure,
                        # not a rejectable complete problem.
                        raise ValueError("truncated token at byte %d"%absolute) from error
                    self._reject("byte %d: %s"%(absolute,error))
                if self._ready:
                    emitted.extend(self._ready)
                    self._ready=[]
            # Bytes before the held-back tail are permanently consumed.
            self.offset += pos
            del self.buffer[:pos]
            if len(self.buffer) > self.limit:
                raise ValueError("record too large")
            if final and self.buffer and not self._comment:
                raise ValueError("truncated token at byte %d"%self.offset)
            if final and not self._sync:
                raise ValueError("truncated problem at byte %d"%self.offset)
        except Exception:
            self.failed=True
            raise
        return emitted


def coordinate_records(path, chunk=4096):
    parser=CoordinateReader()
    with open(path,"rb") as source:
        while True:
            data=source.read(chunk)
            if not data:
                yield from parser.feed(b"",final=True)
                return
            yield from parser.feed(data)


def sniff_coordinate(data):
    for line in data.splitlines():
        code=line.split(b"#",1)[0].split()
        if code:
            return code[0] == b"problem"
    return False


def distances(obj):
    return [[math.fsum((v-w)**2 for v,w in zip(x,y)) for y in obj["y"]] for x in obj["x"]]


def evaluate(obj, theta=0.0):
    if "cost" in obj:
        # An explicit matrix is the base cost surface and is scaled exactly like
        # a squared-distance matrix: cost = exp(theta) * C. This preserves costs
        # that do not come from any distance and lets them drive the learned
        # scale; at theta=0 the matrix is used unchanged (the explicit reference).
        obj=validate_explicit(obj)
        scale=math.exp(theta)
        scaled=[[scale*v for v in row] for row in obj["cost"]]
        result=solve(scaled,obj["a"],obj["b"],obj["epsilon"])
        result["gradient"]=math.fsum(scale*c*p
                                     for cr,pr in zip(obj["cost"],result["plan"])
                                     for c,p in zip(cr,pr))
        result["id"]=obj["id"]
        return result
    distance=distances(obj)
    scale=math.exp(theta)
    result=solve([[scale*v for v in row] for row in distance],obj["a"],obj["b"],obj["epsilon"])
    result["gradient"]=math.fsum(scale*d*p for dr,pr in zip(distance,result["plan"]) for d,p in zip(dr,pr))
    result["id"]=obj["id"]
    return result


def contribution(args):
    return evaluate(*args)


def step(model, batch, workers=1, rate=0.01):
    if not batch or len({r["id"] for r in batch})!=len(batch):
        raise ValueError("empty batch or duplicate identity")
    args=[(validate_explicit(row) if "cost" in row else validate(row),model["theta"])
          for row in batch]
    if workers==1:
        outcomes=list(map(contribution,args))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outcomes=list(pool.map(contribution,args))
    if not all(row["converged"] for row in outcomes):
        raise ValueError("unconverged batch")
    mass=math.fsum(math.fsum(row["a"]) for row in batch)
    gradient=math.fsum(row["gradient"] for row in outcomes)/mass
    velocity=0.8*model["velocity"]+gradient
    theta=model["theta"]-rate*velocity
    if not all(math.isfinite(v) for v in (velocity,theta)):
        raise ValueError("nonfinite update")
    return dict(theta=theta,velocity=velocity,iteration=model["iteration"]+1)


def save(model,path):
    path=Path(path)
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as handle:
        temp=Path(handle.name)
        try:
            json.dump(model,handle,allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def fixture(n=16,m=12,seed=18):
    rng=random.Random(seed)
    return dict(id="case-"+str(seed),x=[[rng.random(),rng.random()] for _ in range(n)],
                y=[[rng.random(),rng.random()] for _ in range(m)],
                a=[1/n]*n,b=[1/m]*m,epsilon=0.3)


def coordinate_fixture(n=24,m=20,seed=18):
    """Every coordinate is stated, so the dense matrix is fully determined."""
    rng=random.Random(seed)
    cost=[[rng.uniform(0.1,2.0) for _ in range(m)] for _ in range(n)]
    return dict(id="coord-"+str(seed),cost=cost,a=[1/n]*n,b=[1/m]*m,
                epsilon=0.3,symmetric=False)


def symmetric_fixture(k=8,seed=18):
    rng=random.Random(seed)
    matrix=[[0.0]*k for _ in range(k)]
    for i in range(k):
        for j in range(i,k):
            value=rng.uniform(0.1,2.0)
            matrix[i][j]=matrix[j][i]=value
    return dict(id="sym-"+str(seed),cost=matrix,a=[1/k]*k,b=[1/k]*k,
                epsilon=0.3,symmetric=True)


def coordinate_text(record):
    """Render an explicit cost record as the coordinate text grammar."""
    n,m=len(record["cost"]),len(record["cost"][0])
    symmetric=bool(record.get("symmetric"))
    coordinates=((i,j) for i in range(n) for j in range(m)
                 if not symmetric or j >= i)
    entries=["%d %d %.17g"%(i,j,record["cost"][i][j]) for i,j in coordinates]
    lines=["problem %s n %d m %d epsilon %.17g %sentries %d"
           % (record["id"],n,m,record["epsilon"],
              "symmetric " if symmetric else "",len(entries))]
    lines.append("a "+" ".join("%.17g"%v for v in record["a"]))
    lines.append("b "+" ".join("%.17g"%v for v in record["b"]))
    lines.append(" ".join(entries))
    lines.append("end")
    return "\n".join(lines)+"\n"


def load_batch(path, chunk=4096, fmt="auto"):
    raw=Path(path).read_bytes()
    is_coord = sniff_coordinate(raw) if fmt=="auto" else fmt=="coordinate"
    if not is_coord:
        return list(records(path,chunk)), []
    parser=CoordinateReader()
    batch=[]
    with open(path,"rb") as source:
        while True:
            data=source.read(chunk)
            if not data:
                batch.extend(parser.feed(b"",final=True))
                break
            batch.extend(parser.feed(data))
    return batch, parser.errors


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["fixture","coordinate-fixture","solve","train","report"])
    parser.add_argument("path",nargs="?")
    parser.add_argument("--chunk",type=int,default=4096)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--model")
    parser.add_argument("--save")
    parser.add_argument("--format",choices=["auto","json","coordinate"],default="auto")
    args=parser.parse_args()
    if args.chunk<1 or args.workers<1:
        parser.error("chunk and workers must be positive")
    if args.command=="fixture":
        print(json.dumps(fixture(),ensure_ascii=False))
        return
    if args.command=="coordinate-fixture":
        print(coordinate_text(coordinate_fixture()),end="")
        return
    model=json.loads(Path(args.model).read_text()) if args.model else dict(theta=0.,velocity=0.,iteration=0)
    batch,rejected=load_batch(args.path,args.chunk,args.format)
    for item in rejected:
        print("rejected: "+item["error"],file=sys.stderr)
    if args.command=="train":
        result=step(model,batch,args.workers)
        if args.save: save(result,args.save)
    else:
        outcomes=[evaluate(row,model["theta"]) for row in batch]
        result=outcomes if args.command=="solve" else dict(records=len(outcomes),
              rejected=len(rejected),
              unconverged=sum(not row["converged"] for row in outcomes),
              mean_cost=math.fsum(row["value"] for row in outcomes)/len(outcomes) if outcomes else None,
              maximum_residual=max((row["residual"] for row in outcomes),default=0.))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    if rejected:
        sys.exit(2)


if __name__=="__main__":
    main()
