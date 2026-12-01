using System.Diagnostics;
using System.Diagnostics.Tracing;
using System.Text.Json;
using Microsoft.Diagnostics.NETCore.Client;
using Microsoft.Diagnostics.Tracing.Etlx;
using Microsoft.Diagnostics.Tracing.EventPipe;

if(args[0]=="capture")
{
    int pid=int.Parse(args[1]);
    var cp=Process.GetProcessById(pid);
    using var file=File.Create(args[2]);
    var c=new DiagnosticsClient(pid);
    var providers=new[]{new EventPipeProvider("Microsoft-DotNETCore-SampleProfiler",EventLevel.Informational)};
    var before=cp.TotalProcessorTime;var clock=Stopwatch.StartNew();
    using(var session=c.StartEventPipeSession(providers,requestRundown:true,circularBufferMB:24))
    {
        var copied=session.EventStream.CopyToAsync(file);
        await Task.Delay(TimeSpan.FromSeconds(32));session.Stop();await copied.WaitAsync(TimeSpan.FromSeconds(22));
    }
    Console.WriteLine(JsonSerializer.Serialize(new {pid,seconds=clock.Elapsed.TotalSeconds,cpuSeconds=(cp.TotalProcessorTime-before).TotalSeconds}));return;
}
var source=TraceLog.CreateFromEventPipeDataFile(Path.GetFullPath(args[1]));
using var trace=new TraceLog(source);
var counts=new Dictionary<string,int>();var leaf=new Dictionary<string,int>();var inclusive=new Dictionary<string,int>();var stackKeys=new Dictionary<string,int>();
var stages=new Dictionary<string,int>();var external=new Dictionary<string,int>();int mainTid=0;
foreach(var s in trace.Events.ByEventType<ClrThreadSampleTraceData>())
{
    var names=new List<string>();
    for(var frame=s.CallStack();frame!=null;frame=frame.Caller)names.Add(frame.CodeAddress.FullMethodName);
    string kind=s.Type.ToString();Inc(counts,kind);
    if(names.Any(n=>n.Contains("Sts2Headless.Server.Run")))mainTid=s.ThreadID;
    var stage=names.Any(n=>n.Contains("Observation.EncodeBody"))?"observation"
        :names.Any(n=>n.Contains("RunSession.Choose"))?"simulation"
        :names.Any(n=>n.Contains("RunSession.GetDecision"))?"candidates"
        :names.Any(n=>n.Contains("RunSession.Begin"))?"reset":names.Any(n=>n.Contains("Sts2Headless.Server.Run"))?"protocol":"other";
    if(kind!="Managed")
    {
        Inc(external,stage+" | "+string.Join(" < ",names.Take(3)));continue;
    }
    Inc(stages,stage);
    Inc(leaf,stage+" | "+(names.FirstOrDefault()??"unknown"));
    foreach(var n in names.Distinct())Inc(inclusive,stage+" | "+n);
    Inc(stackKeys,stage+" | "+string.Join(" < ",names.Take(5)));
}
var report=new{counts,mainTid,stages,managedLeaf=Top(leaf,140),managedInclusive=Top(inclusive,230),managedStacks=Top(stackKeys,100),external=Top(external,60)};
File.WriteAllText(args[2],JsonSerializer.Serialize(report,new JsonSerializerOptions{WriteIndented=true}));Console.WriteLine(JsonSerializer.Serialize(counts));
static void Inc(Dictionary<string,int> d,string k)=>d[k]=d.GetValueOrDefault(k)+1;
static Dictionary<string,int> Top(Dictionary<string,int> d,int n)=>d.OrderByDescending(k=>k.Value).Take(n).ToDictionary();
