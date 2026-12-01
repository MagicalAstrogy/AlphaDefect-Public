using System.Diagnostics.Tracing;
using System.Reflection.Metadata;
using System.Reflection.Metadata.Ecma335;
using System.Reflection.PortableExecutable;
using Microsoft.Diagnostics.NETCore.Client;
using Microsoft.Diagnostics.Tracing;
using Microsoft.Diagnostics.Tracing.Parsers.Clr;

int pid=int.Parse(args[0]);string dir=args[1];string trace=Path.Combine(dir,"methods.nettrace");
if(args.Length>2 && args[2]=="perfmap")
{
    string map=Path.Combine(Path.GetTempPath(),$"perf-{pid}.map");
    string copy=Path.Combine(dir,"runtime-perf.map");
    if(File.Exists(copy))return;
    var client=new DiagnosticsClient(pid);
    bool own=!File.Exists(map);
    if(own)client.EnablePerfMap(PerfMapType.PerfMap);
    try
    {
        for(int i=0;i<30 && !File.Exists(map);i++)await Task.Delay(100);
        await Task.Delay(250);
        File.Copy(map,copy);
        Console.WriteLine($"Retrieved the runtime's native map for {pid}: {new FileInfo(copy).Length} bytes");
    }
    finally { if(own)client.DisablePerfMap(); }
    return;
}
var providers=new[]{new EventPipeProvider("Microsoft-Windows-DotNETRuntime",EventLevel.Verbose,0x38)};
var config=new EventPipeSessionConfiguration(providers,8,rundownKeyword:0x138,requestStackwalk:false);
using(var session=new DiagnosticsClient(pid).StartEventPipeSession(config))
using(var stream=File.Create(trace))
{
    var data=session.EventStream.CopyToAsync(stream);
    await Task.Delay(300);session.Stop();await data.WaitAsync(TimeSpan.FromSeconds(24));
}
var ranges=new Dictionary<ulong,(int size,long module,int token,string name)>();
var modules=new Dictionary<long,string>();var unknown=new Dictionary<long,Dictionary<int,string>>();
using(var src=new EventPipeEventSource(trace))
{
    var end=new ClrRundownTraceEventParser(src);
    void Module(ModuleLoadUnloadTraceData e) => modules[e.ModuleID]=e.ModuleILPath;
    void Method(MethodLoadUnloadVerboseTraceData e) => ranges[e.MethodStartAddress]=(e.MethodSize,e.ModuleID,e.MethodToken,e.MethodNamespace+"."+e.MethodName);
    void Basic(MethodLoadUnloadTraceData e)
    {
        ranges.TryAdd(e.MethodStartAddress,(e.MethodSize,e.ModuleID,e.MethodToken,""));
    }
    src.Clr.LoaderModuleLoad+=Module;end.LoaderModuleDCStop+=Module;end.LoaderModuleDCStart+=Module;
    src.Clr.MethodLoadVerbose+=Method;end.MethodDCStopVerbose+=Method;end.MethodDCStartVerbose+=Method;
    src.Clr.MethodLoad+=Basic;end.MethodDCStop+=Basic;end.MethodDCStart+=Basic;
    src.Process();
}
string Resolve(long module,int token)
{
    if(!unknown.TryGetValue(module,out var names))
    {
        unknown[module]=names=new();
        if(modules.TryGetValue(module,out var path) && File.Exists(path))try
        {
            using var f=File.OpenRead(path);using var pe=new PEReader(f);
            var md=pe.GetMetadataReader();
            foreach(var th in md.TypeDefinitions)
            {
                var t=md.GetTypeDefinition(th);
                var prefix=md.GetString(t.Namespace)+"."+md.GetString(t.Name);
                foreach(var method in t.GetMethods())
                    names[MetadataTokens.GetToken(method)]=prefix+"."+md.GetString(md.GetMethodDefinition(method).Name);
            }
        }
        catch(BadImageFormatException){}
    }
    return names.GetValueOrDefault(token,"?");
}
using(var file=new StreamWriter(Path.Combine(dir,"methods.tsv")))
    foreach(var pair in ranges.OrderBy(r=>r.Key))
    {
        var (size,module,token,name)=pair.Value;
        var prefix=Path.GetFileNameWithoutExtension(modules.GetValueOrDefault(module,"dynamic"));
        file.WriteLine($"{pair.Key:x}\t{size}\t{prefix}!{(name.Length>0?name:Resolve(module,token))}");
    }
Console.WriteLine($"Enumerated {ranges.Count} native code ranges from {modules.Count} loaded managed modules.");
