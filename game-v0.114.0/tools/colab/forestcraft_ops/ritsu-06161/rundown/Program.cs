using System.Diagnostics.Tracing;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.Diagnostics.NETCore.Client;

int pid = int.Parse(args[0]);
var providers = new[] { new EventPipeProvider("Microsoft-Windows-DotNETRuntime", EventLevel.Informational, 0x8) };
var config = new EventPipeSessionConfiguration(providers, 2, rundownKeyword: 0x108, requestStackwalk: false);
using var session = new DiagnosticsClient(pid).StartEventPipeSession(config);
using var trace = new MemoryStream();
var read = session.EventStream.CopyToAsync(trace);
await Task.Delay(120);
session.Stop();
await read.WaitAsync(TimeSpan.FromSeconds(12));
byte[] contents = trace.ToArray();
var identities = new HashSet<string>();
foreach (var encoding in new Encoding[] { Encoding.Unicode, Encoding.UTF8 })
{
    var prefix = encoding.GetBytes("STS2-RitsuLib.Runtime, Version=");
    int pos = 0, width = encoding == Encoding.Unicode ? 2 : 1;
    while (pos < contents.Length)
    {
        int hit = contents.AsSpan(pos).IndexOf(prefix);
        if (hit < 0) break;
        int start = pos + hit, end = start;
        while (end + width <= contents.Length && end - start < 512 &&
               (contents[end] != 0 || width == 2 && contents[end + 1] != 0)) end += width;
        string name = encoding.GetString(contents, start, end - start);
        if (name.Contains("Culture=neutral") && name.Contains("PublicKeyToken="))
            identities.Add(new AssemblyName(name).FullName);
        pos = start + prefix.Length;
    }
}
Console.WriteLine(JsonSerializer.Serialize(new { pid, provider = "CLR loader rundown", keywords = "0x108", bytes = contents.Length,
    sha256 = Convert.ToHexString(SHA256.HashData(contents)).ToLowerInvariant(), identities }));
return identities.Count == 1 ? 0 : 2;
